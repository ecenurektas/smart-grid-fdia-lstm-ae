"""CLI training and evaluation pipeline for Smart Grid FDIA detection using LSTM-AE."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is on sys.path when invoked as `python src/train.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import prepare_datasets
from src.model import (
    LSTMAutoencoder,
    calibrate_threshold,
    compute_reconstruction_errors,
    evaluate_detector,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate an LSTM-Autoencoder for Smart Grid FDIA detection."
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--seq-len", type=int, default=60, help="Sliding window sequence length.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--hidden-dim", type=int, default=64, help="LSTM hidden dimension.")
    parser.add_argument("--latent-dim", type=int, default=16, help="Bottleneck latent dimension.")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of LSTM layers.")
    parser.add_argument("--dropout", type=float, default=0.1, help="LSTM dropout rate.")
    parser.add_argument(
        "--error-metric",
        type=str,
        default="mse",
        choices=["mse", "mae"],
        help="Per-window reconstruction error metric.",
    )
    parser.add_argument(
        "--threshold-method",
        type=str,
        default="percentile",
        choices=["percentile", "mean_std"],
        help="Threshold calibration method on normal validation errors.",
    )
    parser.add_argument(
        "--threshold-percentile",
        type=float,
        default=99.0,
        help="Percentile used when --threshold-method=percentile.",
    )
    parser.add_argument(
        "--threshold-std",
        type=float,
        default=3.0,
        help="Std multiplier used when --threshold-method=mean_std.",
    )
    parser.add_argument("--n-train-steps", type=int, default=8000, help="Normal train timesteps.")
    parser.add_argument("--n-val-steps", type=int, default=2000, help="Normal val timesteps.")
    parser.add_argument("--n-test-steps", type=int, default=4000, help="Mixed test timesteps.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save metrics JSON, plots, and model weights.",
    )
    return parser.parse_args()


def train_model(
    model: LSTMAutoencoder,
    X_train: np.ndarray,
    X_val: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> dict[str, list[float]]:
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False,
    )

    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: list[float] = []
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for (batch_x,) in val_loader:
                batch_x = batch_x.to(device)
                recon = model(batch_x)
                val_losses.append(float(criterion(recon, batch_x).item()))

        avg_train = float(np.mean(train_losses))
        avg_val = float(np.mean(val_losses))
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch:03d}/{epochs:03d} | train_loss={avg_train:.6f} | val_loss={avg_val:.6f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    return history


def save_reconstruction_plot(
    test_errors: np.ndarray,
    y_test: np.ndarray,
    threshold: float,
    output_path: Path,
    metric: str,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)

    # Panel 1: Time-series of reconstruction errors
    ax0 = axes[0]
    idx = np.arange(len(test_errors))
    ax0.plot(idx, test_errors, label=f"Reconstruction Error ({metric.upper()})", color="#1f77b4", lw=1.0)
    ax0.axhline(threshold, color="#d62728", linestyle="--", lw=1.5, label=f"Threshold ({threshold:.4f})")

    attack_mask = y_test == 1
    if np.any(attack_mask):
        ax0.fill_between(
            idx,
            0,
            np.max(test_errors) * 1.05,
            where=attack_mask,
            color="#ff9896",
            alpha=0.35,
            label="FDIA Ground Truth",
        )
    ax0.set_title("Test Reconstruction Error Over Sliding Windows")
    ax0.set_xlabel("Window Index")
    ax0.set_ylabel(metric.upper())
    ax0.legend(loc="upper right")
    ax0.grid(True, alpha=0.3)

    # Panel 2: Distribution of normal vs attack reconstruction errors
    ax1 = axes[1]
    normal_errs = test_errors[y_test == 0]
    attack_errs = test_errors[y_test == 1]
    bins = 50
    if len(normal_errs) > 0:
        ax1.hist(normal_errs, bins=bins, alpha=0.65, color="#2ca02c", label="Normal", density=True)
    if len(attack_errs) > 0:
        ax1.hist(attack_errs, bins=bins, alpha=0.65, color="#d62728", label="FDIA Attack", density=True)
    ax1.axvline(threshold, color="#111111", linestyle="--", lw=1.5, label=f"Threshold ({threshold:.4f})")
    ax1.set_title("Reconstruction Error Distribution (Normal vs. FDIA)")
    ax1.set_xlabel(f"Reconstruction Error ({metric.upper()})")
    ax1.set_ylabel("Density")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Preparing smart grid dataset (seq_len={args.seq_len}, device={device})...")
    dataset = prepare_datasets(
        n_train_steps=args.n_train_steps,
        n_val_steps=args.n_val_steps,
        n_test_steps=args.n_test_steps,
        seq_len=args.seq_len,
        seed=args.seed,
    )

    X_train = dataset["X_train"]
    X_val = dataset["X_val"]
    X_test = dataset["X_test"]
    y_test = dataset["y_test"]
    attack_types_test = dataset["attack_types_test"]
    n_features = X_train.shape[2]

    print(
        f"Dataset shapes | train={X_train.shape} | val={X_val.shape} | "
        f"test={X_test.shape} | attack_windows={int(np.sum(y_test == 1))}/{len(y_test)}"
    )

    model = LSTMAutoencoder(
        input_dim=n_features,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )

    history = train_model(
        model=model,
        X_train=X_train,
        X_val=X_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
    )

    val_errors = compute_reconstruction_errors(
        model, X_val, batch_size=args.batch_size, device=device, metric=args.error_metric
    )
    test_errors = compute_reconstruction_errors(
        model, X_test, batch_size=args.batch_size, device=device, metric=args.error_metric
    )

    threshold = calibrate_threshold(
        val_errors,
        method=args.threshold_method,
        percentile=args.threshold_percentile,
        n_std=args.threshold_std,
    )

    metrics = evaluate_detector(
        errors=test_errors,
        y_true=y_test,
        threshold=threshold,
        attack_types=attack_types_test,
    )

    summary = {
        "config": vars(args),
        "device": str(device),
        "feature_names": dataset["feature_names"],
        "history": history,
        "metrics": metrics,
    }

    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_path = output_dir / "reconstruction_error.png"
    save_reconstruction_plot(
        test_errors=test_errors,
        y_test=y_test,
        threshold=threshold,
        output_path=plot_path,
        metric=args.error_metric,
    )

    model_path = output_dir / "lstm_ae_model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "input_dim": n_features,
                "hidden_dim": args.hidden_dim,
                "latent_dim": args.latent_dim,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
            },
            "threshold": threshold,
            "error_metric": args.error_metric,
        },
        model_path,
    )

    print("\n=== Evaluation Summary ===")
    print(f"Threshold ({args.threshold_method}): {metrics['threshold']:.6f}")
    print(
        f"Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | "
        f"F1: {metrics['f1_score']:.4f} | ROC-AUC: {metrics['roc_auc']}"
    )
    print(f"Confusion Matrix: {metrics['confusion_matrix']}")
    if "per_attack_type" in metrics:
        print("Per-Attack Detection Rates:")
        for atk, stats in metrics["per_attack_type"].items():
            print(
                f"  - {atk:8s}: {stats['detected_windows']}/{stats['total_windows']} "
                f"({stats['detection_rate'] * 100:.1f}%)"
            )
    print(f"\nSaved metrics to: {metrics_path}")
    print(f"Saved plot to:    {plot_path}")
    print(f"Saved model to:   {model_path}")


if __name__ == "__main__":
    main()
