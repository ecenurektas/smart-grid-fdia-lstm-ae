"""Smart grid telemetry generation and preprocessing package."""

from .generator import (
    ATTACK_TYPES,
    FEATURE_COLUMNS,
    generate_normal_telemetry,
    inject_bias_attack,
    inject_fdia_attacks,
    inject_ramp_attack,
    inject_replay_attack,
    inject_scaling_attack,
)
from .preprocessing import (
    create_sliding_windows,
    create_window_labels,
    fit_scaler,
    prepare_datasets,
)

__all__ = [
    "ATTACK_TYPES",
    "FEATURE_COLUMNS",
    "generate_normal_telemetry",
    "inject_bias_attack",
    "inject_scaling_attack",
    "inject_ramp_attack",
    "inject_replay_attack",
    "inject_fdia_attacks",
    "fit_scaler",
    "create_sliding_windows",
    "create_window_labels",
    "prepare_datasets",
]
