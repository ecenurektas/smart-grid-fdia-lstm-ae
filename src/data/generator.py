"""Synthetic smart grid IoT telemetry generator and FDIA attack injectors."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "voltage_pu",
    "current_a",
    "active_power_kw",
    "reactive_power_kvar",
    "frequency_hz",
    "power_factor",
]

ATTACK_TYPES: tuple[str, ...] = ("normal", "bias", "scaling", "ramp", "replay")


def generate_normal_telemetry(
    n_steps: int = 10000,
    freq_minutes: int = 5,
    seed: int = 42,
    start_time: str = "2026-01-01 00:00:00",
) -> pd.DataFrame:
    """Generate realistic multivariate smart grid telemetry under normal operation.

    Simulates a 400V 3-phase distribution feeder with daily and weekly load
    periodicity, correlated electrical variables, and Gaussian sensor noise.

    Args:
        n_steps: Number of time steps to generate.
        freq_minutes: Sampling interval in minutes.
        seed: Random seed for reproducibility.
        start_time: ISO timestamp string for the first sample.

    Returns:
        DataFrame with DatetimeIndex and columns ``FEATURE_COLUMNS``.
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be positive.")

    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=start_time, periods=n_steps, freq=f"{freq_minutes}min")

    hours = np.arange(n_steps, dtype=np.float64) * (freq_minutes / 60.0)
    hour_of_day = hours % 24.0
    day_of_week = (hours / 24.0) % 7.0

    # Daily double-peak load profile (morning ramp + evening peak) + weekend dip
    daily_cycle = (
        0.55
        + 0.25 * np.sin(2.0 * np.pi * (hour_of_day - 7.0) / 24.0)
        + 0.15 * np.sin(4.0 * np.pi * (hour_of_day - 16.0) / 24.0)
    )
    weekend_factor = np.where(day_of_week >= 5.0, 0.88, 1.0)

    # Smooth AR(1) stochastic load variation
    ar_noise = np.zeros(n_steps, dtype=np.float64)
    innovations = rng.normal(0.0, 0.03, size=n_steps)
    for t in range(1, n_steps):
        ar_noise[t] = 0.96 * ar_noise[t - 1] + innovations[t]

    normalized_load = np.clip(daily_cycle * weekend_factor + ar_noise, 0.15, 1.35)

    # Active power (kW) on a nominal 150 kW feeder
    active_power_kw = 150.0 * normalized_load + rng.normal(0.0, 1.2, size=n_steps)
    active_power_kw = np.clip(active_power_kw, 10.0, None)

    # Power factor slightly lower during high inductive load
    power_factor = (
        0.95
        - 0.04 * (normalized_load - 0.5)
        + rng.normal(0.0, 0.006, size=n_steps)
    )
    power_factor = np.clip(power_factor, 0.78, 0.995)

    # Reactive power (kVAR) derived from active power and power factor
    tan_phi = np.tan(np.arccos(power_factor))
    reactive_power_kvar = active_power_kw * tan_phi + rng.normal(0.0, 0.8, size=n_steps)
    reactive_power_kvar = np.clip(reactive_power_kvar, 0.5, None)

    # Voltage (per-unit): slight voltage drop proportional to feeder load
    voltage_pu = (
        1.015
        - 0.035 * normalized_load
        + rng.normal(0.0, 0.0025, size=n_steps)
    )

    # 3-phase line current (A) at 400V nominal line-to-line voltage
    apparent_power_kva = np.sqrt(active_power_kw**2 + reactive_power_kvar**2)
    v_line_kv = 0.4 * voltage_pu
    current_a = apparent_power_kva / (np.sqrt(3.0) * v_line_kv) + rng.normal(0.0, 1.5, size=n_steps)
    current_a = np.clip(current_a, 1.0, None)

    # Grid frequency (Hz): nominal 50 Hz with minor droop on rapid load changes
    load_delta = np.diff(normalized_load, prepend=normalized_load[0])
    frequency_hz = 50.0 - 0.15 * load_delta + rng.normal(0.0, 0.015, size=n_steps)

    return pd.DataFrame(
        {
            "voltage_pu": voltage_pu,
            "current_a": current_a,
            "active_power_kw": active_power_kw,
            "reactive_power_kvar": reactive_power_kvar,
            "frequency_hz": frequency_hz,
            "power_factor": power_factor,
        },
        index=timestamps,
    )


def _resolve_target_cols(
    df: pd.DataFrame,
    target_cols: Optional[Sequence[str]],
    rng: np.random.Generator,
) -> list[str]:
    if target_cols is not None:
        return list(target_cols)
    n_cols = int(rng.integers(1, min(4, len(df.columns)) + 1))
    return list(rng.choice(df.columns, size=n_cols, replace=False))


def inject_bias_attack(
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    target_cols: Optional[Sequence[str]] = None,
    magnitude_std: float = 3.0,
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Inject a constant bias/offset FDIA into selected measurements."""
    rng = rng or np.random.default_rng()
    out = df.copy()
    cols = _resolve_target_cols(out, target_cols, rng)
    for col in cols:
        sign = rng.choice([-1.0, 1.0])
        col_std = float(out[col].std())
        out.iloc[start_idx:end_idx, out.columns.get_loc(col)] += sign * magnitude_std * col_std
    return out


def inject_scaling_attack(
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    target_cols: Optional[Sequence[str]] = None,
    scale_factor: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Inject a multiplicative scaling FDIA into selected measurements."""
    rng = rng or np.random.default_rng()
    out = df.copy()
    cols = _resolve_target_cols(out, target_cols, rng)
    for col in cols:
        factor = scale_factor if scale_factor is not None else float(rng.choice([0.75, 0.82, 1.18, 1.28]))
        out.iloc[start_idx:end_idx, out.columns.get_loc(col)] *= factor
    return out


def inject_ramp_attack(
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    target_cols: Optional[Sequence[str]] = None,
    max_drift_std: float = 4.0,
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Inject a stealthy linear ramp/drift FDIA into selected measurements."""
    rng = rng or np.random.default_rng()
    out = df.copy()
    cols = _resolve_target_cols(out, target_cols, rng)
    length = end_idx - start_idx
    ramp = np.linspace(0.0, 1.0, length)
    for col in cols:
        sign = rng.choice([-1.0, 1.0])
        col_std = float(out[col].std())
        out.iloc[start_idx:end_idx, out.columns.get_loc(col)] += sign * max_drift_std * col_std * ramp
    return out


def inject_replay_attack(
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    target_cols: Optional[Sequence[str]] = None,
    source_offset: int = 288,
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Inject a replay/freeze FDIA by replaying past telemetry or freezing values."""
    rng = rng or np.random.default_rng()
    out = df.copy()
    cols = _resolve_target_cols(out, target_cols, rng)
    length = end_idx - start_idx

    for col in cols:
        col_idx = out.columns.get_loc(col)
        if start_idx >= source_offset and rng.random() < 0.5:
            src_start = start_idx - source_offset
            src_end = src_start + length
            out.iloc[start_idx:end_idx, col_idx] = df.iloc[src_start:src_end, col_idx].to_numpy()
        else:
            # Freeze sensor at the value just before the attack
            freeze_val = df.iloc[max(0, start_idx - 1), col_idx]
            out.iloc[start_idx:end_idx, col_idx] = freeze_val
    return out


def inject_fdia_attacks(
    df: pd.DataFrame,
    attack_ratio: float = 0.15,
    min_duration: int = 30,
    max_duration: int = 120,
    attack_types: Sequence[str] = ("bias", "scaling", "ramp", "replay"),
    seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Inject multiple non-overlapping FDIA segments into a telemetry DataFrame.

    Args:
        df: Normal telemetry DataFrame.
        attack_ratio: Approximate fraction of time steps to corrupt (0 < r < 0.8).
        min_duration: Minimum attack segment length in time steps.
        max_duration: Maximum attack segment length in time steps.
        attack_types: Allowed attack types among ("bias", "scaling", "ramp", "replay").
        seed: Random seed for reproducibility.

    Returns:
        Tuple of ``(attacked_df, binary_labels, attack_type_labels)`` where:
            - ``attacked_df``: DataFrame of shape ``(T, n_features)``.
            - ``binary_labels``: ``int64`` ndarray of shape ``(T,)`` (0=normal, 1=attack).
            - ``attack_type_labels``: ``str`` ndarray of shape ``(T,)``.
    """
    if not 0.0 < attack_ratio < 0.8:
        raise ValueError("attack_ratio must be in (0.0, 0.8).")

    injectors = {
        "bias": inject_bias_attack,
        "scaling": inject_scaling_attack,
        "ramp": inject_ramp_attack,
        "replay": inject_replay_attack,
    }
    for atype in attack_types:
        if atype not in injectors:
            raise ValueError(f"Unknown attack type '{atype}'. Expected one of {tuple(injectors)}.")

    rng = np.random.default_rng(seed)
    n_steps = len(df)
    target_attack_steps = int(n_steps * attack_ratio)
    margin = max(min_duration, 20)

    attacked_df = df.copy()
    binary_labels = np.zeros(n_steps, dtype=np.int64)
    attack_type_labels = np.full(n_steps, "normal", dtype=object)

    injected_steps = 0
    attempts = 0
    max_attempts = 500

    while injected_steps < target_attack_steps and attempts < max_attempts:
        attempts += 1
        duration = int(rng.integers(min_duration, max_duration + 1))
        if n_steps - 2 * margin <= duration:
            break
        start_idx = int(rng.integers(margin, n_steps - margin - duration))
        end_idx = start_idx + duration

        # Keep a small buffer between attacks so segments do not overlap
        buf_start = max(0, start_idx - 10)
        buf_end = min(n_steps, end_idx + 10)
        if np.any(binary_labels[buf_start:buf_end] == 1):
            continue

        atype = str(rng.choice(attack_types))
        attacked_df = injectors[atype](attacked_df, start_idx, end_idx, rng=rng)
        binary_labels[start_idx:end_idx] = 1
        attack_type_labels[start_idx:end_idx] = atype
        injected_steps += duration

    return attacked_df, binary_labels, attack_type_labels.astype(str)
