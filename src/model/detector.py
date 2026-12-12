"""Reconstruction-error anomaly detection, threshold calibration, and evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset


def compute_reconstruction_errors(
    model: torch.nn.Module,
    data: np.ndarray | torch.Tensor,
    batch_size: int = 128,
    device: str | torch.device = "cpu",
    metric: str = "mse",
) -> np.ndarray:
    """Compute per-window reconstruction error (MSE or MAE).

    Args:
        model: Trained LSTMAutoencoder model.
        data: Windowed array/tensor of shape (N, seq_len, n_features).
        batch_size: Inference batch size.
        device: Torch device ('cpu' or 'cuda').
        metric: Error metric, either 'mse' or 'mae'.

    Returns:
        1D numpy array of shape (N,) containing per-window reconstruction errors.
    """
    if metric not in ("mse", "mae"):
        raise ValueError(f"Unsupported metric '{metric}'. Expected 'mse' or 'mae'.")

    if isinstance(data, np.ndarray):
        tensor_data = torch.tensor(data, dtype=torch.float32)
    else:
        tensor_data = data.to(dtype=torch.float32)

    loader = DataLoader(TensorDataset(tensor_data), batch_size=batch_size, shuffle=False)
    model.eval()
    model.to(device)

    errors: list[np.ndarray] = []
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            recon = model(batch_x)
            if metric == "mse":
                err = torch.mean((batch_x - recon) ** 2, dim=(1, 2))
            else:
                err = torch.mean(torch.abs(batch_x - recon), dim=(1, 2))
            errors.append(err.cpu().numpy())

    return np.concatenate(errors, axis=0)


def calibrate_threshold(
    val_errors: np.ndarray,
    method: str = "percentile",
    percentile: float = 99.0,
    n_std: float = 3.0,
) -> float:
    """Calibrate anomaly threshold on normal validation reconstruction errors.

    Args:
        val_errors: 1D array of reconstruction errors from normal validation windows.
        method: 'percentile' (default, 99th percentile) or 'mean_std' (mean + n_std * std).
        percentile: Percentile value when method == 'percentile'.
        n_std: Number of standard deviations when method == 'mean_std'.

    Returns:
        Scalar float threshold.
    """
    val_errors = np.asarray(val_errors, dtype=np.float64)
    if method == "percentile":
        return float(np.percentile(val_errors, percentile))
    if method == "mean_std":
        return float(np.mean(val_errors) + n_std * np.std(val_errors))
    raise ValueError(f"Unsupported threshold method '{method}'. Expected 'percentile' or 'mean_std'.")


def evaluate_detector(
    errors: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    attack_types: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate FDIA detection performance against ground-truth window labels.

    Args:
        errors: 1D array of per-window reconstruction errors.
        y_true: 1D binary array (0 = normal, 1 = FDIA attack).
        threshold: Anomaly threshold (error > threshold -> attack).
        attack_types: Optional 1D array of attack-type strings per window
            (e.g., 'normal', 'bias', 'scaling', 'ramp', 'replay').

    Returns:
        JSON-serializable dictionary of evaluation metrics.
    """
    errors = np.asarray(errors, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (errors > threshold).astype(int)

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    if len(np.unique(y_true)) > 1:
        roc_auc: float | None = float(roc_auc_score(y_true, errors))
    else:
        roc_auc = None

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    result: dict[str, Any] = {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "total_windows": int(len(y_true)),
        "attack_windows": int(np.sum(y_true == 1)),
        "normal_windows": int(np.sum(y_true == 0)),
    }

    if attack_types is not None:
        attack_types_arr = np.asarray(attack_types)
        per_attack: dict[str, dict[str, Any]] = {}
        for label in sorted(set(attack_types_arr.tolist())):
            mask = attack_types_arr == label
            total = int(np.sum(mask))
            flagged = int(np.sum(y_pred[mask] == 1))
            rate = float(flagged / total) if total > 0 else 0.0
            per_attack[str(label)] = {
                "total_windows": total,
                "detected_windows": flagged,
                "detection_rate": rate,
            }
        result["per_attack_type"] = per_attack

    return result
