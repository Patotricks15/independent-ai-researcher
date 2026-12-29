"""Fashion-MNIST pilots: representation dimension, pruning and double descent."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import RESULTS, SEED, images, save_result


class FashionNet(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, width)
        self.fc3 = nn.Linear(width, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.hidden(x))

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x).relu()).relu()


def train_model(x: np.ndarray, y: np.ndarray, width: int, seed: int, epochs: int) -> FashionNet:
    torch.manual_seed(seed)
    model = FashionNet(width)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=128,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(xb), yb).backward()
            optimizer.step()
    return model.eval()


def predict(model: FashionNet, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with torch.inference_mode():
        inputs = torch.from_numpy(x)
        return model(inputs).argmax(dim=1).numpy(), model.hidden(inputs).numpy()


def participation_ratio(activations: np.ndarray) -> tuple[float, np.ndarray]:
    if len(activations) < 2:
        raise ValueError("At least two activations are required")
    covariance = np.cov(activations, rowvar=False)
    eigenvalues = np.maximum(np.linalg.eigvalsh(np.atleast_2d(covariance)), 0)[::-1]
    denominator = np.square(eigenvalues).sum()
    if denominator <= 0:
        raise ValueError("All activations have zero variance")
    return float(eigenvalues.sum() ** 2 / denominator), eigenvalues


def prune(model: FashionNet, fraction: float, method: str, seed: int) -> FashionNet:
    if not 0 <= fraction <= 1 or method not in {"magnitude", "random"}:
        raise ValueError("Invalid pruning condition")
    result = copy.deepcopy(model)
    weights = [param for name, param in result.named_parameters() if name.endswith("weight")]
    flat = torch.cat([weight.detach().flatten() for weight in weights])
    n = int(round(len(flat) * fraction))
    if method == "magnitude":
        order = torch.argsort(flat.abs(), stable=True)
    else:
        order = torch.randperm(len(flat), generator=torch.Generator().manual_seed(seed))
    mask = torch.ones_like(flat)
    mask[order[:n]] = 0
    offset = 0
    with torch.no_grad():
        for weight in weights:
            size = weight.numel()
            weight.mul_(mask[offset:offset + size].reshape_as(weight))
            offset += size
    return result


def min_norm_fit(features: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(features, targets, rcond=1e-10)[0]


def plot_double_descent(rows: list[dict], n_train: int, output: Path) -> None:
    widths = sorted({row["width"] for row in rows})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for col, noise in enumerate((0.0, 0.1)):
        subset = [row for row in rows if row["noise_fraction"] == noise]
        for row_idx, (metric, color) in enumerate((("test_mse", "#d57858"), ("train_mse", "#397e91"))):
            ax = axes[row_idx, col]
            arr = np.asarray([[row[metric] for row in subset if row["width"] == width] for width in widths])
            if arr.shape != (len(widths), 3):
                raise ValueError(f"Incomplete double-descent observations: {metric}")
            ax.plot(widths, np.median(arr, axis=1), marker="o", color=color, label=metric)
            ax.fill_between(widths, arr.min(axis=1), arr.max(axis=1), alpha=0.15, color=color)
            ax.axvline(n_train, color="#777777", linestyle="--", label="Training sample count")
            ax.set(ylabel="Mean squared error", yscale="log" if row_idx == 0 else "linear")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
            if row_idx == 0:
                ax.set_title(f"Training label flips: {noise:.0%}")
            else:
                ax.set_xlabel("Random-feature width")
    fig.suptitle("Minimum-norm interpolation: median and range across 3 seeds\n"
                 "Test MSE uses a log scale; training MSE uses a linear scale")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_dimension(rows: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for item in rows:
        eig = np.asarray(item["eigenvalues"])
        fraction = eig / eig.sum()
        keep = fraction >= 1e-8
        axes[0].plot(np.arange(1, len(eig) + 1)[keep], fraction[keep], alpha=0.7,
                     label=f"width {item['width']}, seed {item['seed']}")
        axes[1].scatter(item["participation_ratio"], item["test_accuracy"], label=str(item["width"]))
    axes[0].set(yscale="log", xlabel="Eigenvalue rank", ylabel="Fraction of activation variance",
                title="Validation activations (fractions >= 1e-8)")
    axes[1].set(xlabel="Participation ratio", ylabel="Test accuracy",
                title="Descriptive comparison (8 runs)", ylim=(0, 1))
    axes[0].legend(fontsize=6, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run_dimension(models: list[dict], output: Path) -> None:
    rows = [{key: value for key, value in item.items() if key != "model"} for item in models]
    rho = spearmanr([row["participation_ratio"] for row in rows], [row["test_accuracy"] for row in rows])
    result = {"dataset": "Fashion-MNIST", "seed": SEED, "rows": rows,
              "spearman_ratio_vs_accuracy": float(rho.statistic) if np.isfinite(rho.statistic) else None,
              "caution": "Exploratory; model widths and seeds vary together, no causal interpretation."}
    folder = save_result("12-intrinsic-dimension", result, output)
    plot_dimension(rows, folder / "figure.png")


def run_pruning(model: FashionNet, x_test: np.ndarray, y_test: np.ndarray, output: Path) -> None:
    rows = []
    for fraction in (0, 0.25, 0.5, 0.75, 0.9, 0.95):
        for method in ("magnitude", "random"):
            seeds = [SEED] if method == "magnitude" else [SEED, SEED + 1, SEED + 2]
            for seed in seeds:
                predicted, _ = predict(prune(model, fraction, method, seed), x_test)
                rows.append({"fraction_pruned": fraction, "method": method, "seed": seed,
                             "accuracy": float(np.mean(predicted == y_test))})
    folder = save_result("13-sparsity", {"dataset": "Fashion-MNIST", "rows": rows,
        "notes": "One trained model, no retraining; dense tensors, not measured memory or speed."}, output)
    fig, ax = plt.subplots(figsize=(7, 4))
    for method, color in (("magnitude", "#397e91"), ("random", "#d57858")):
        subset = [row for row in rows if row["method"] == method]
        xs = sorted({row["fraction_pruned"] for row in subset})
        means = [np.mean([r["accuracy"] for r in subset if r["fraction_pruned"] == x]) for x in xs]
        low = [min(r["accuracy"] for r in subset if r["fraction_pruned"] == x) for x in xs]
        high = [max(r["accuracy"] for r in subset if r["fraction_pruned"] == x) for x in xs]
        ax.plot(xs, means, marker="o", label=method, color=color)
        if method == "random":
            ax.fill_between(xs, low, high, color=color, alpha=0.2, label="Random mask range (3 seeds)")
    ax.set(xlabel="Fraction of weights zeroed", ylabel="Test accuracy", ylim=(0, 1),
           title="Global unstructured pruning, no fine-tuning")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "figure.png", dpi=160)
    plt.close(fig)


def run_double_descent(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray,
                       y_test: np.ndarray, output: Path) -> None:
    train_mask = np.isin(y_train, [0, 6])
    test_mask = np.isin(y_test, [0, 6])
    x, y = x_train[train_mask], np.where(y_train[train_mask] == 0, -1.0, 1.0)
    xt, yt = x_test[test_mask], np.where(y_test[test_mask] == 0, -1.0, 1.0)
    if len(x) < 256 or len(xt) < 100:
        raise ValueError("Insufficient examples for binary double-descent pilot")
    x, y = x[:256], y[:256]
    widths = [16, 32, 64, 96, 128, 160, 192, 224, 240, 256, 272, 320, 384, 512]
    rows = []
    for seed in (SEED, SEED + 1, SEED + 2):
        rng = np.random.default_rng(seed)
        weights = rng.normal(size=(x.shape[1], max(widths))) / np.sqrt(x.shape[1])
        bias = rng.uniform(0, 2 * np.pi, size=max(widths))
        phi = np.cos(x @ weights + bias)
        phit = np.cos(xt @ weights + bias)
        permutation = rng.permutation(len(y))
        for noise in (0.0, 0.1):
            targets = y.copy()
            targets[permutation[:round(noise * len(y))]] *= -1
            for width in widths:
                coefficients = min_norm_fit(phi[:, :width], targets)
                train_pred = phi[:, :width] @ coefficients
                test_pred = phit[:, :width] @ coefficients
                rows.append({"seed": seed, "noise_fraction": noise, "width": width,
                             "train_mse": float(np.mean((train_pred - targets) ** 2)),
                             "test_mse": float(np.mean((test_pred - yt) ** 2)),
                             "test_accuracy": float(np.mean((test_pred >= 0) == (yt >= 0)))})
        print(f"Double descent seed {seed} completed", flush=True)
    folder = save_result("19-double-descent", {"dataset": "Fashion-MNIST classes 0 vs 6",
        "n_train": len(y), "n_test": len(yt), "rows": rows,
        "notes": "Minimum-norm random Fourier features; training labels only are flipped. No result assumed."}, output)
    plot_double_descent(rows, len(y), folder / "figure.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1 or args.epochs < 1:
        parser.error("threads and epochs must be positive")
    for name in ("12-intrinsic-dimension", "13-sparsity", "19-double-descent"):
        if (args.output / name).exists() and any((args.output / name).iterdir()):
            raise FileExistsError(f"Output directory is not empty: {args.output / name}")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        train_images, labels = images("fashion-train.parquet", "image", 5000)
        test_images, y_test = images("fashion-test.parquet", "image", 3000)
        x = train_images.reshape(len(train_images), -1).astype(np.float32) / 255
        x_test = test_images.reshape(len(test_images), -1).astype(np.float32) / 255
        x_train, x_val, y_train, y_val = train_test_split(x, labels, test_size=1000, stratify=labels,
                                                         random_state=SEED)
        models = []
        for width in (16, 32, 64, 128):
            for seed in (SEED, SEED + 1):
                model = train_model(x_train, y_train, width, seed, args.epochs)
                predictions, _ = predict(model, x_test)
                _, hidden = predict(model, x_val)
                ratio, eigenvalues = participation_ratio(hidden)
                models.append({"model": model, "width": width, "seed": seed, "epochs": args.epochs,
                               "participation_ratio": ratio, "eigenvalues": eigenvalues.tolist(),
                               "validation_accuracy": float(np.mean(predict(model, x_val)[0] == y_val)),
                               "test_accuracy": float(np.mean(predictions == y_test))})
                print(f"width={width} seed={seed} accuracy={models[-1]['test_accuracy']:.3f}", flush=True)
        run_dimension(models, args.output)
        reference = next(item["model"] for item in models if item["width"] == 64 and item["seed"] == SEED)
        run_pruning(reference, x_test, y_test, args.output)
        run_double_descent(x_train, y_train, x_test, y_test, args.output)


if __name__ == "__main__":
    main()
