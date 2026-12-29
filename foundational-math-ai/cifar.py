"""CIFAR-10 pilots: feature-space shift, rotation robustness and OOD detection."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import RESULTS, SEED, images, save_result


class CifarNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x))


def tensor_images(images_array: np.ndarray) -> torch.Tensor:
    if images_array.ndim != 4 or images_array.shape[-1] != 3:
        raise ValueError(f"Expected NHWC RGB images, got {images_array.shape}")
    return torch.from_numpy(images_array.copy()).permute(0, 3, 1, 2).float() / 255


def rotate_batch(batch: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    radians = angles * (torch.pi / 180)
    cos = radians.cos()
    sin = radians.sin()
    theta = torch.zeros((len(batch), 2, 3), dtype=batch.dtype, device=batch.device)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    return F.grid_sample(batch, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def train_model(x: torch.Tensor, y: np.ndarray, augmented: bool, epochs: int) -> CifarNet:
    torch.manual_seed(SEED)
    model = CifarNet()
    loader = DataLoader(TensorDataset(x, torch.from_numpy(y)), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            if augmented:
                angles = (torch.rand(len(xb)) * 40) - 20
                xb = rotate_batch(xb, angles)
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(xb), yb).backward()
            optimizer.step()
        print(f"augmented={augmented} epoch={epoch + 1}/{epochs}", flush=True)
    return model.eval()


def infer(model: CifarNet, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    logits, features = [], []
    with torch.inference_mode():
        for batch in x.split(128):
            latent = model.encoder(batch)
            logits.append(model.classifier(latent).numpy())
            features.append(latent.numpy())
    return np.concatenate(logits), np.concatenate(features)


def sliced_wasserstein(x: np.ndarray, y: np.ndarray, directions: np.ndarray) -> float:
    if x.ndim != 2 or y.ndim != 2 or directions.ndim != 2 or len(x) == 0 or x.shape != y.shape \
            or directions.shape[1] != x.shape[1] or len(directions) == 0:
        raise ValueError("Expected non-empty equal-shaped samples and matching projection directions")
    xp = np.sort(x @ directions.T, axis=0)
    yp = np.sort(y @ directions.T, axis=0)
    return float(np.mean(np.abs(xp - yp)))


def rbf_mmd2(x: np.ndarray, y: np.ndarray, sigma: float) -> float:
    if sigma <= 0:
        raise ValueError("RBF bandwidth must be positive")
    kernel = lambda a, b: np.exp(-cdist(a, b, "sqeuclidean") / (2 * sigma ** 2))
    return float(max(0.0, kernel(x, x).mean() + kernel(y, y).mean() - 2 * kernel(x, y).mean()))


def rotate_images(x: np.ndarray, angle: int) -> np.ndarray:
    if angle == 0:
        return x.copy()
    return np.stack([np.asarray(Image.fromarray(row).rotate(angle, resample=Image.Resampling.BILINEAR))
                     for row in x])


def shifted(x: np.ndarray, kind: str, amount: float) -> np.ndarray:
    if kind == "rotation":
        return rotate_images(x, int(amount))
    if kind == "brightness":
        return np.stack([np.asarray(ImageEnhance.Brightness(Image.fromarray(row)).enhance(amount)) for row in x])
    if kind == "noise":
        rng = np.random.default_rng(SEED)
        return np.clip(x.astype(float) + rng.normal(0, amount * 255, x.shape), 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown shift {kind}")


def plot_shift(rows: list[dict], correlations: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("sliced_wasserstein", "mmd2_biased"), strict=True):
        for row in rows:
            ax.scatter(row[metric], 1 - row["accuracy"])
            ax.annotate(row["condition"], (row[metric], 1 - row["accuracy"]), xytext=(3, 4),
                        textcoords="offset points", fontsize=7)
        rho = correlations[metric]
        ax.set(xlabel=metric, ylabel="Test error", title=f"Spearman rho = {rho:.2f}" if rho is not None
               else "Spearman rho undefined")
        ax.margins(x=0.13, y=0.15)
        ax.grid(alpha=0.2)
    fig.suptitle("Distribution shift in learned CIFAR-10 features")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run_symmetry(models: list[CifarNet], x_test: np.ndarray, y_test: np.ndarray, output: Path) -> None:
    rows = []
    for angle in (-30, -20, -10, 0, 10, 20, 30):
        x = tensor_images(rotate_images(x_test, angle))
        for name, model in zip(("plain", "rotation_augmented"), models, strict=True):
            logits, _ = infer(model, x)
            rows.append({"angle_degrees": angle, "model": name,
                         "accuracy": float(np.mean(logits.argmax(axis=1) == y_test))})
    folder = save_result("11-symmetry", {"dataset": "CIFAR-10", "rows": rows,
        "notes": "One seed; 20-degree rotation augmentation and zero-fill; some rotated images may be ambiguous."}, output)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in ("plain", "rotation_augmented"):
        subset = [r for r in rows if r["model"] == name]
        ax.plot([r["angle_degrees"] for r in subset], [r["accuracy"] for r in subset],
                marker="o", label=name)
    ax.set(xlabel="Rotation angle (degrees)", ylabel="Test accuracy", ylim=(0, 1),
           title="Rotation robustness, matched epochs")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(folder / "figure.png", dpi=160)
    plt.close(fig)


def run_shift(model: CifarNet, x_val: np.ndarray, x_test: np.ndarray, y_test: np.ndarray, output: Path) -> None:
    n = min(len(x_val), len(x_test))
    _, reference = infer(model, tensor_images(x_val[:n]))
    rng = np.random.default_rng(SEED)
    directions = rng.normal(size=(64, reference.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    distances = cdist(reference, reference)
    nonzero = distances[distances > 0]
    if not len(nonzero):
        raise ValueError("Reference features are constant")
    sigma = float(np.median(nonzero))
    rows = []
    conditions = [("rotation", 0), ("rotation", 10), ("rotation", 20), ("rotation", 30),
                  ("brightness", 0.6), ("brightness", 1.4),
                  ("noise", 0.04), ("noise", 0.08), ("noise", 0.12)]
    for kind, amount in conditions:
        x = shifted(x_test[:n], kind, amount)
        logits, features = infer(model, tensor_images(x))
        rows.append({"condition": f"{kind}:{amount}", "accuracy": float(np.mean(logits.argmax(1) == y_test[:n])),
                     "sliced_wasserstein": sliced_wasserstein(reference, features, directions),
                     "mmd2_biased": rbf_mmd2(reference, features, sigma)})
    correlations = {}
    for name in ("sliced_wasserstein", "mmd2_biased"):
        value = spearmanr([row[name] for row in rows], [1 - row["accuracy"] for row in rows]).statistic
        correlations[name] = float(value) if np.isfinite(value) else None
    folder = save_result("01-metric-shift", {"dataset": "CIFAR-10", "reference_n": n,
        "test_n": n, "reference_rbf_sigma": sigma, "rows": rows, "spearman_vs_error": correlations,
        "notes": "64 fixed random projections; biased RBF MMD^2; shifts share test images and are not independent."}, output)
    plot_shift(rows, correlations, folder / "figure.png")


def score_ood(id_val: np.ndarray, id_test: np.ndarray, ood: np.ndarray) -> dict:
    labels = np.r_[np.ones(len(id_test)), np.zeros(len(ood))]
    scores = np.r_[id_test, ood]
    threshold = float(np.quantile(id_val, 0.05))
    return {"auroc": float(roc_auc_score(labels, scores)),
            "aupr_id": float(average_precision_score(labels, scores)),
            "threshold_validation_5pct": threshold,
            "test_id_accept_rate": float(np.mean(id_test >= threshold)),
            "test_ood_accept_rate": float(np.mean(ood >= threshold))}


def run_ood(model: CifarNet, x_val: np.ndarray, x_test: np.ndarray, svhn: np.ndarray, output: Path) -> None:
    val, _ = infer(model, tensor_images(x_val))
    test, _ = infer(model, tensor_images(x_test))
    ood, _ = infer(model, tensor_images(svhn))
    def scores(logits: np.ndarray, mode: str) -> np.ndarray:
        values = torch.from_numpy(logits)
        if mode == "max_softmax":
            return values.softmax(-1).max(-1).values.numpy()
        if mode == "negative_energy":
            return values.logsumexp(-1).numpy()
        raise ValueError(f"Unknown score: {mode}")
    results = {mode: score_ood(scores(val, mode), scores(test, mode), scores(ood, mode))
               for mode in ("max_softmax", "negative_energy")}
    folder = save_result("24-ood-detection", {"in_distribution": "CIFAR-10",
        "out_of_distribution": "SVHN cropped digits", "validation_id": len(val), "test_id": len(test),
        "test_ood": len(ood), "scores": results,
        "notes": "Threshold set only from ID validation; ID and OOD are sampled equally for AUPR."}, output)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, mode in zip(axes, ("max_softmax", "negative_energy"), strict=True):
        ax.hist(scores(test, mode), bins=30, density=True, alpha=0.6, label="CIFAR-10 test")
        ax.hist(scores(ood, mode), bins=30, density=True, alpha=0.6, label="SVHN test")
        ax.axvline(results[mode]["threshold_validation_5pct"], color="black", linestyle="--",
                   label="ID validation 5% threshold")
        ax.set(xlabel="ID confidence score", ylabel="Density",
               title=f"{mode}, AUROC={results[mode]['auroc']:.3f}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "figure.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.threads < 1 or args.epochs < 1:
        parser.error("threads and epochs must be positive")
    for name in ("01-metric-shift", "11-symmetry", "24-ood-detection"):
        if (args.output / name).exists() and any((args.output / name).iterdir()):
            raise FileExistsError(f"Output directory is not empty: {args.output / name}")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        x, y = images("cifar-train.parquet", "img", 4000)
        x_test, y_test = images("cifar-test.parquet", "img", 800)
        x_ood, _ = images("svhn-test.parquet", "image", 800)
        x_train, x_val, y_train, _ = train_test_split(x, y, test_size=600, stratify=y, random_state=SEED)
        train_tensor = tensor_images(x_train)
        models = [train_model(train_tensor, y_train, aug, args.epochs) for aug in (False, True)]
        run_symmetry(models, x_test, y_test, args.output)
        run_shift(models[0], x_val, x_test, y_test, args.output)
        run_ood(models[0], x_val, x_test, x_ood, args.output)


if __name__ == "__main__":
    main()
