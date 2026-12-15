"""Round 0 baseline harness for OEMSensorAdaptAgent.

Minimal passthrough hooks only — performs no automatic geometric, unit,
coordinate-frame, quaternion, or distortion repairs.
"""

from __future__ import annotations

from typing import Any


def preprocess_config(
    raw_config: dict[str, Any],
    calibration_targets: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pass raw configuration through without geometric transformation.

    Args:
        raw_config: Raw OEM sensor configuration dictionary.
        calibration_targets: List of 3D->2D correspondences, each shaped as
            ``{"point_3d_ego": [x, y, z], "pixel_2d_obs": [u, v]}`` where
            ``point_3d_ego`` is in standard vehicle FLU (meters) and
            ``pixel_2d_obs`` is in OpenCV image pixels.
    """
    return {"raw_config": raw_config}


def build_system_prompt(
    default_prompt: str,
    skills: list[Any],
    memories: list[dict[str, Any]],
) -> str:
    """Return assembled system prompt unchanged."""
    return default_prompt


def postprocess_output(
    parsed_output: dict[str, Any],
    raw_config: dict[str, Any],
    calibration_targets: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return parsed output unchanged."""
    return parsed_output
