"""G2 joint-space contract shared by the reader, statistics tool and policy."""

import dataclasses

import numpy as np

FORMAT = "g2_lerobot_scratch_global_joint16_v4"
DIM = 16
MIN_EPISODE_LENGTH = 100
ASSET_ID = "g2_joint16"
COLUMNS = {"state": "observation.state", "actions": "action"}


def validate_info(info):
    """Reject different robot layouts even if they have 16 channels too."""
    if info.get("format") != FORMAT:
        raise ValueError(f"Expected {FORMAT}, got {info.get('format')!r}")
    layout = {"joint": list(range(14)), "left_effector": [14], "right_effector": [15]}
    for column in COLUMNS.values():
        feature = info["features"][column]
        if tuple(feature["shape"]) != (DIM,):
            raise ValueError(f"{column} must have {DIM} channels")
        fields = feature["field_descriptions"]
        for part, indices in layout.items():
            name = f"{column.split('.')[-1]}/{part}/position"
            if fields.get(name, {}).get("indices") != indices:
                raise ValueError(f"Expected {name} at indices {indices}")


def joint16(values, name):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim not in (1, 2) or values.shape[-1] != DIM or not values.size:
        raise ValueError(f"G2 {name} requires {DIM} channels, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite G2 {name}")
    return values


def prepare_stats(stats):
    """Validate both spaces, restoring float32 after the JSON round trip."""
    if not stats or set(stats) != set(COLUMNS):
        raise ValueError("G2 needs state and actions statistics from scripts/compute_g2_norm_stats.py")
    for key, entry in stats.items():
        for name in ("mean", "std", "q01", "q99"):
            value = getattr(entry, name)
            if np.shape(value) != (DIM,) or not np.isfinite(value).all():
                raise ValueError(f"G2 {key}.{name} must have {DIM} finite values")
        if np.any(entry.q99 <= entry.q01) or np.any(entry.std < 0):
            raise ValueError(f"Invalid G2 {key} normalization range")
    return {
        key: dataclasses.replace(
            entry, **{k: getattr(entry, k).astype(np.float32) for k in ("mean", "std", "q01", "q99")}
        )
        for key, entry in stats.items()
    }
