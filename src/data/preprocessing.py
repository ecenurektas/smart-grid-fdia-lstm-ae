"""Preprocessing, scaling, sliding-window creation, and dataset split helpers."""

from __future__ import annotations

from typing import Any, Literal, Optional, Tuple, Union

import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .generator import FEATURE_COLUMNS, generate_normal_telemetry, inject_fdia_attacks

ScalerType = Union[StandardScaler, MinMaxScaler]


def fit_scaler(
    train_data: np.ndarray,
    scaler_type: Literal["standard", "minmax"] = "standard",
) -> ScalerType:
    """Fit a feature scaler strictly on normal training telemetry.

    Args:
        train_data: 2D array of shape ``(T_train, n_features)``.
        scaler_type: Either ``"standard"`` (StandardScaler) or ``"minmax"`` (MinMaxScaler).

    Returns:
        Fitted scikit-learn scaler.
    """
    if scaler_type == "standard":
        scaler: ScalerType = StandardScaler()
    elif scaler_type == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Use 'standard' or 'minmax'.")
    scaler.fit(train_data)
    return scaler


def create_sliding_windows(
    data: np.ndarray,
    seq_len: int = 60,
    step: int = 1,
) -> np.ndarray:
    """Slice a 2D time series into overlapping 3D sliding windows.

    Args:
        data: 2D array of shape ``(T, n_features)``.
        seq_len: Window length (number of time steps per sequence).
        step: Stride between consecutive windows.

    Returns:
        3D float32 array of shape ``(N, seq_len, n_features)``.
    """
    if data.ndim != 2:
        raise ValueError(f"Expected 2D array (T, n_features), got shape {data.shape}.")
    n_steps = data.shape[0]
    if n_steps < seq_len:
        raise ValueError(f"Data length ({n_steps}) is smaller than seq_len ({seq_len}).")
    if step <= 0:
        raise ValueError("step must be positive.")

    starts = range(0, n_steps - seq_len + 1, step)
    windows = np.stack([data[i : i + seq_len] for i in starts], axis=0)
    return windows.astype(np.float32)


def create_window_labels(
    binary_labels: np.ndarray,
    seq_len: int = 60,
    step: int = 1,
    attack_types: Optional[np.ndarray] = None,
    label_strategy: Literal["any", "last", "majority"] = "any",
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Aggregate point-level FDIA labels into window-level labels.

    Args:
        binary_labels: 1D binary array of shape ``(T,)`` (0=normal, 1=attack).
        seq_len: Window length matching ``create_sliding_windows``.
        step: Window stride matching ``create_sliding_windows``.
        attack_types: Optional 1D string array of shape ``(T,)`` with attack names.
        label_strategy: How to assign a window label:
            - ``"any"``: 1 if any point in the window is under attack.
            - ``"last"``: label of the final time step in the window.
            - ``"majority"``: 1 if >= 50% of points in the window are under attack.

    Returns:
        Tuple ``(window_labels, window_attack_types)`` where ``window_labels`` has
        shape ``(N,)`` (int64) and ``window_attack_types`` has shape ``(N,)`` (str)
        or ``None`` if ``attack_types`` was not provided.
    """
    n_steps = len(binary_labels)
    if n_steps < seq_len:
        raise ValueError(f"Label length ({n_steps}) is smaller than seq_len ({seq_len}).")

    starts = list(range(0, n_steps - seq_len + 1, step))
    win_labels = np.zeros(len(starts), dtype=np.int64)
    win_types = np.full(len(starts), "normal", dtype=object) if attack_types is not None else None

    for idx, s in enumerate(starts):
        seg = binary_labels[s : s + seq_len]
        if label_strategy == "any":
            is_attack = int(np.any(seg == 1))
        elif label_strategy == "last":
            is_attack = int(seg[-1] == 1)
        elif label_strategy == "majority":
            is_attack = int(np.mean(seg) >= 0.5)
        else:
            raise ValueError(f"Unknown label_strategy '{label_strategy}'.")

        win_labels[idx] = is_attack
        if win_types is not None and is_attack == 1:
            seg_types = attack_types[s : s + seq_len]
            non_normal = seg_types[seg_types != "normal"]
            if len(non_normal) > 0:
                vals, counts = np.unique(non_normal, return_counts=True)
                win_types[idx] = vals[int(np.argmax(counts))]

    return win_labels, (win_types.astype(str) if win_types is not None else None)


def prepare_datasets(
    n_train_steps: int = 8000,
    n_val_steps: int = 2000,
    n_test_steps: int = 4000,
    seq_len: int = 60,
    step: int = 1,
    scaler_type: Literal["standard", "minmax"] = "standard",
    attack_ratio: float = 0.15,
    label_strategy: Literal["any", "last", "majority"] = "any",
    seed: int = 42,
) -> dict[str, Any]:
    """End-to-end data pipeline for LSTM Autoencoder FDIA detection.

    Generates a continuous normal telemetry series, splits it chronologically into
    train (normal), validation (normal), and test (normal + injected FDIA), fits
    the scaler on train only, and builds sliding windows.

    Returns:
        Dictionary with keys:
            - ``X_train``: float32 ndarray ``(N_train, seq_len, n_features)`` (normal only)
            - ``X_val``: float32 ndarray ``(N_val, seq_len, n_features)`` (normal only)
            - ``X_test``: float32 ndarray ``(N_test, seq_len, n_features)`` (normal + FDIA)
            - ``y_test``: int64 ndarray ``(N_test,)`` (0=normal, 1=attack)
            - ``attack_types_test``: str ndarray ``(N_test,)``
            - ``scaler``: fitted StandardScaler or MinMaxScaler
            - ``feature_names``: list of feature column names
            - ``raw_test_df``: unscaled attacked test DataFrame ``(n_test_steps, n_features)``
            - ``raw_test_labels``: point-level int64 ndarray ``(n_test_steps,)``
            - ``raw_test_attack_types``: point-level str ndarray ``(n_test_steps,)``
    """
    total_steps = n_train_steps + n_val_steps + n_test_steps
    full_df = generate_normal_telemetry(n_steps=total_steps, seed=seed)

    train_df = full_df.iloc[:n_train_steps]
    val_df = full_df.iloc[n_train_steps : n_train_steps + n_val_steps]
    test_normal_df = full_df.iloc[n_train_steps + n_val_steps :]

    test_attacked_df, raw_test_labels, raw_test_attack_types = inject_fdia_attacks(
        test_normal_df,
        attack_ratio=attack_ratio,
        seed=seed + 1,
    )

    scaler = fit_scaler(train_df[FEATURE_COLUMNS].to_numpy(), scaler_type=scaler_type)

    train_scaled = scaler.transform(train_df[FEATURE_COLUMNS].to_numpy())
    val_scaled = scaler.transform(val_df[FEATURE_COLUMNS].to_numpy())
    test_scaled = scaler.transform(test_attacked_df[FEATURE_COLUMNS].to_numpy())

    X_train = create_sliding_windows(train_scaled, seq_len=seq_len, step=step)
    X_val = create_sliding_windows(val_scaled, seq_len=seq_len, step=step)
    X_test = create_sliding_windows(test_scaled, seq_len=seq_len, step=step)

    y_test, attack_types_test = create_window_labels(
        raw_test_labels,
        seq_len=seq_len,
        step=step,
        attack_types=raw_test_attack_types,
        label_strategy=label_strategy,
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_test": y_test,
        "attack_types_test": attack_types_test,
        "scaler": scaler,
        "feature_names": list(FEATURE_COLUMNS),
        "raw_test_df": test_attacked_df,
        "raw_test_labels": raw_test_labels,
        "raw_test_attack_types": raw_test_attack_types,
    }
