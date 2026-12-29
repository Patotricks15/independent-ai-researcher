"""UCI pilots: neural ODE discretization, Laplace uncertainty and calibration."""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import RESULTS, SEED, binary_metrics, checked_path, har, save_result


class SharedFieldNet(nn.Module):
    def __init__(self, features: int, steps: int, method: str) -> None:
        super().__init__()
        if steps < 1 or method not in {"euler", "heun"}:
            raise ValueError("Invalid integration method")
        self.encoder = nn.Linear(features, 32)
        self.field = nn.Linear(32, 32)
        self.head = nn.Linear(32, 6)
        self.steps = steps
        self.method = method

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x).tanh()
        dt = 1.0 / self.steps
        for _ in range(self.steps):
            first = self.field(z).tanh()
            if self.method == "heun":
                second = self.field(z + dt * first).tanh()
                z = z + dt * (first + second) / 2
            else:
                z = z + dt * first
        return self.head(z)


def train_ode(x: np.ndarray, y: np.ndarray, method: str, steps: int, epochs: int) -> SharedFieldNet:
    torch.manual_seed(SEED)
    model = SharedFieldNet(x.shape[1], steps, method)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=256,
                        shuffle=True, generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(xb), yb).backward()
            optimizer.step()
        print(f"{method} steps={steps} epoch={epoch + 1}/{epochs}", flush=True)
    return model.eval()


def plot_ode(rows: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    baseline = {r["noise_std"]: r["test_accuracy"] for r in rows if r["method"] == "euler" and r["steps"] == 4}
    for method, steps in (("euler", 4), ("euler", 8), ("heun", 4)):
        group = [r for r in rows if r["method"] == method and r["steps"] == steps]
        x = [r["noise_std"] for r in group]
        y = [r["test_accuracy"] for r in group]
        label = f"{method}, {steps} steps ({group[0]['field_evaluations']} evals)"
        axes[0].plot(x, y, marker="o", label=label)
        if (method, steps) != ("euler", 4):
            axes[1].plot(x, [(r["test_accuracy"] - baseline[r["noise_std"]]) * 100 for r in group],
                         marker="o", label=label)
    axes[0].set(xlabel="Noise std (standardized features)", ylabel="Test accuracy",
                title="Absolute accuracy", ylim=(0, 1))
    axes[1].axhline(0, color="#777", linestyle="--")
    axes[1].set(xlabel="Noise std (standardized features)", ylabel="Difference in percentage points",
                title="Difference versus Euler, 4 steps")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle("Same test subjects and perturbations; one training seed")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run_ode(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
            x_test: np.ndarray, y_test: np.ndarray, epochs: int, output: Path, subjects: dict) -> None:
    rows = []
    rng = np.random.default_rng(SEED)
    noise = rng.normal(size=x_test.shape).astype(np.float32)
    for method, steps in (("euler", 4), ("euler", 8), ("heun", 4)):
        model = train_ode(x_train, y_train, method, steps, epochs)
        with torch.inference_mode():
            val_acc = float((model(torch.from_numpy(x_val)).argmax(1).numpy() == y_val).mean())
            for sigma in (0.0, 0.1, 0.2, 0.4):
                perturbed = torch.from_numpy(x_test + sigma * noise)
                acc = float((model(perturbed).argmax(1).numpy() == y_test).mean())
                rows.append({"method": method, "steps": steps, "field_evaluations": steps * (2 if method == "heun" else 1),
                             "noise_std": sigma, "validation_accuracy": val_acc, "test_accuracy": acc})
    folder = save_result("07-neural-dynamics", {"dataset": "UCI HAR", "epochs": epochs, "seed": SEED,
        "subjects": subjects, "rows": rows,
        "notes": "Learned shared field, Euler and Heun; same epochs and initialization. Equal field evaluations do not imply equal wall time."}, output)
    plot_ode(rows, folder / "figure.png")


def laplace_draws(x: np.ndarray, y: np.ndarray, draws: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    classifier = LogisticRegression(C=1.0, fit_intercept=False, max_iter=2000).fit(x, y)
    theta = classifier.coef_[0]
    p = expit(x @ theta)
    hessian = x.T @ ((p * (1 - p))[:, None] * x) + np.eye(x.shape[1])
    covariance = np.linalg.inv(hessian)
    rng = np.random.default_rng(seed)
    samples = rng.multivariate_normal(theta, covariance, size=draws, check_valid="raise")
    return theta, samples


def reliability_points(y: np.ndarray, p: np.ndarray) -> list[dict]:
    bins = np.minimum((p * 10).astype(int), 9)
    return [{"n": int(mask.sum()), "predicted": float(p[mask].mean()), "observed": float(y[mask].mean())}
            for i in range(10) if (mask := bins == i).any()]


def run_laplace(x_train: np.ndarray, y_train: np.ndarray, groups_train: np.ndarray,
                x_test: np.ndarray, y_test: np.ndarray, output: Path, subjects: dict) -> None:
    train_mask = np.isin(y_train, [3, 4])
    test_mask = np.isin(y_test, [3, 4])
    y = (y_train[train_mask] == 4).astype(int)
    yt = (y_test[test_mask] == 4).astype(int)
    x = x_train[train_mask]
    xt = x_test[test_mask]
    groups = groups_train[train_mask]
    pca = PCA(n_components=16, random_state=SEED).fit(x)
    x = np.column_stack((np.ones(len(x)), pca.transform(x)))
    xt = np.column_stack((np.ones(len(xt)), pca.transform(xt)))
    theta, samples = laplace_draws(x, y, 300, SEED)
    map_p = expit(xt @ theta)
    draws = expit(xt @ samples.T)
    laplace_p = draws.mean(axis=1)
    rng = np.random.default_rng(SEED)
    unique = np.unique(groups)
    ensemble = []
    for _ in range(8):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(groups == group) for group in sampled])
        classifier = LogisticRegression(C=1.0, fit_intercept=False, max_iter=2000).fit(x[indices], y[indices])
        ensemble.append(classifier.predict_proba(xt)[:, 1])
    ensemble_p = np.mean(ensemble, axis=0)
    result = {"dataset": "UCI HAR: sitting versus standing", "seed": SEED, "subjects": subjects,
              "n_train": len(y), "n_test": len(yt), "pca_components": 16,
              "laplace_draws": 300, "bootstrap_ensemble_models": 8,
              "methods": {name: binary_metrics(yt, p) for name, p in
                          (("map", map_p), ("laplace", laplace_p), ("subject_bootstrap_ensemble", ensemble_p))},
              "reliability": {name: reliability_points(yt, p) for name, p in
                              (("map", map_p), ("laplace", laplace_p), ("subject_bootstrap_ensemble", ensemble_p))},
              "notes": "Gaussian approximation to ridge-logistic posterior; ensemble resamples training subjects; no claim of exact epistemic uncertainty."}
    uncertainty = draws.std(axis=1)
    bins = np.array_split(np.argsort(uncertainty), 5)
    result["uncertainty_bins"] = [{"n": len(ind), "mean_sd": float(uncertainty[ind].mean()),
                                   "error_rate": float(np.mean((laplace_p[ind] >= 0.5) != yt[ind]))}
                                  for ind in bins]
    folder = save_result("17-laplace-uncertainty", result, output)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([0, 1], [0, 1], "--", color="#777")
    for name, points in result["reliability"].items():
        axes[0].plot([r["predicted"] for r in points], [r["observed"] for r in points],
                     marker="o", label=name)
    axes[0].set(xlabel="Mean predicted probability", ylabel="Observed fraction",
                title="Binary reliability; 10 bins", xlim=(0, 1), ylim=(0, 1))
    axes[0].legend(fontsize=8)
    axes[1].plot([r["mean_sd"] for r in result["uncertainty_bins"]],
                 [r["error_rate"] for r in result["uncertainty_bins"]], marker="o")
    axes[1].set(xlabel="Mean posterior predictive standard deviation",
                ylabel="Error rate", title="Five equal-size uncertainty bins", ylim=(0, 1))
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(folder / "figure.png", dpi=160)
    plt.close(fig)


def run_calibration(output: Path, threads: int) -> None:
    with zipfile.ZipFile(checked_path("bank.zip")) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read("bank.zip"))) as inner:
            with inner.open("bank-full.csv") as handle:
                frame = pd.read_csv(handle, sep=";")
    y = (frame.pop("y") == "yes").to_numpy(dtype=int)
    frame = frame.drop(columns=["duration"])
    x_train, x_rest, y_train, y_rest = train_test_split(frame, y, test_size=0.4, stratify=y, random_state=SEED)
    x_cal, x_test, y_cal, y_test = train_test_split(x_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=SEED)
    categorical = list(x_train.select_dtypes(exclude=np.number).columns)
    numeric = [col for col in x_train.columns if col not in categorical]
    transform = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
                                   ("num", "passthrough", numeric)])
    forest = make_pipeline(transform, RandomForestClassifier(n_estimators=100, min_samples_leaf=10,
                                                              n_jobs=threads, random_state=SEED))
    forest.fit(x_train, y_train)
    p_cal = forest.predict_proba(x_cal)[:, 1]
    p_test = forest.predict_proba(x_test)[:, 1]
    calibrator = LogisticRegression(max_iter=1000).fit(logit(np.clip(p_cal, 1e-8, 1 - 1e-8)).reshape(-1, 1), y_cal)
    platt = calibrator.predict_proba(logit(np.clip(p_test, 1e-8, 1 - 1e-8)).reshape(-1, 1))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal, y_cal).predict(p_test)
    baseline = np.full(len(y_test), float(np.mean(y_train)))
    methods = {"raw_forest": p_test, "platt": platt, "isotonic": iso, "train_prevalence": baseline}
    result = {"dataset": "UCI Bank Marketing bank-full", "seed": SEED,
              "n_train": len(y_train), "n_calibration": len(y_cal), "n_test": len(y_test),
              "positive_prevalence_test": float(np.mean(y_test)),
              "methods": {name: binary_metrics(y_test, p) for name, p in methods.items()},
              "reliability": {name: reliability_points(y_test, p) for name, p in methods.items()},
              "notes": "Random stratified row split, no client IDs; duration excluded because it is known after the call."}
    folder = save_result("18-probability-calibration", result, output)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([0, 1], [0, 1], "--", color="#777")
    for name, points in result["reliability"].items():
        axes[0].plot([p["predicted"] for p in points], [p["observed"] for p in points], marker="o", label=name)
    axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
                ylabel="Observed fraction", title="Test reliability, 10 equal-width bins")
    axes[0].legend(fontsize=8)
    names = list(methods)
    xpos = np.arange(len(names))
    axes[1].bar(xpos - 0.18, [result["methods"][n]["brier"] for n in names], width=0.36, label="Brier")
    axes[1].bar(xpos + 0.18, [result["methods"][n]["ece_10"] for n in names], width=0.36, label="ECE")
    axes[1].set(xticks=xpos, xticklabels=names, ylabel="Score (lower is better)", title="Test metrics")
    axes[1].tick_params(axis="x", labelrotation=25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(folder / "figure.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.threads < 1 or args.epochs < 1:
        parser.error("threads and epochs must be positive")
    for name in ("07-neural-dynamics", "17-laplace-uncertainty", "18-probability-calibration"):
        if (args.output / name).exists() and any((args.output / name).iterdir()):
            raise FileExistsError(f"Output directory is not empty: {args.output / name}")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        x, y, groups, x_test, y_test, test_groups = har()
        train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(x, y, groups))
        scaler = StandardScaler().fit(x[train_idx])
        x_train = scaler.transform(x[train_idx]).astype(np.float32)
        x_val = scaler.transform(x[val_idx]).astype(np.float32)
        x_test = scaler.transform(x_test).astype(np.float32)
        subjects = {"train": len(np.unique(groups[train_idx])), "validation": len(np.unique(groups[val_idx])),
                    "test": len(np.unique(test_groups))}
        if (set(groups[train_idx]) & set(groups[val_idx])
                or set(groups[train_idx]) & set(test_groups)
                or set(groups[val_idx]) & set(test_groups)):
            raise ValueError("Subject overlap between train, validation or test")
        run_ode(x_train, y[train_idx], x_val, y[val_idx], x_test, y_test, args.epochs, args.output, subjects)
        run_laplace(x_train, y[train_idx], groups[train_idx], x_test, y_test, args.output, subjects)
        run_calibration(args.output, args.threads)


if __name__ == "__main__":
    main()
