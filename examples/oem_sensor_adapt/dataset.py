"""Deterministic synthetic dataset for heterogeneous OEM sensor calibration.

Generates 12 physically grounded automotive calibration tasks:
  - 7 Train tasks   (veh_cal_01 .. veh_cal_07)
  - 5 Hold-out tasks (veh_cal_08 .. veh_cal_12)

Each task supplies:
  1. A raw heterogeneous OEM sensor configuration with realistic engineering defects.
  2. 8-10 physical 3D->2D calibration target correspondences (points in standard
     vehicle FLU frame and observed image pixels in OpenCV camera frame), making
     the true calibration uniquely identifiable from projective geometry.

Conventions:
  - Vehicle (ego) frame: standard right-handed FLU (X forward, Y left, Z up), meters.
  - Camera optical frame: standard right-handed OpenCV RDF (X right, Y down, Z forward).
  - Projection: OpenCV pinhole + 5-param plumb_bob distortion [k1, k2, p1, p2, k3].
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# Canonical rotation from ego FLU (X fwd, Y left, Z up) to OpenCV optical (X right, Y down, Z fwd)
R_FLU_TO_OPTICAL = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

# Standard axis mapping matrices C such that P_src = C @ P_FLU (all right-handed, det=+1)
C_FLU_TO_FRD = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


def euler_xyz_to_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Intrinsic/extrinsic XYZ rotation matrix: R = Rz(rz) @ Ry(ry) @ Rx(rx)."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def euler_zyx_to_matrix(rz: float, ry: float, rx: float) -> np.ndarray:
    """ZYX rotation matrix: R = Rx(rx) @ Ry(ry) @ Rz(rz)."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rx @ Ry @ Rz


def matrix_to_euler_xyz_rad(R: np.ndarray) -> tuple[float, float, float]:
    """Decompose SO(3) matrix R = Rz(rz) @ Ry(ry) @ Rx(rx) into (rx, ry, rz) radians."""
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-8:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rx = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        rz = 0.0
    return (rx, ry, rz)


def matrix_to_quaternion_wxyz(R: np.ndarray) -> list[float]:
    """Convert SO(3) rotation matrix to unit quaternion [w, x, y, z]."""
    trace = float(np.trace(R))
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (float(R[2, 1]) - float(R[1, 2])) / s
        y = (float(R[0, 2]) - float(R[2, 0])) / s
        z = (float(R[1, 0]) - float(R[0, 1])) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + float(R[0, 0]) - float(R[1, 1]) - float(R[2, 2]))
        w = (float(R[2, 1]) - float(R[1, 2])) / s
        x = 0.25 * s
        y = (float(R[0, 1]) + float(R[1, 0])) / s
        z = (float(R[0, 2]) + float(R[2, 0])) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + float(R[1, 1]) - float(R[0, 0]) - float(R[2, 2]))
        w = (float(R[0, 2]) - float(R[2, 0])) / s
        x = (float(R[0, 1]) + float(R[1, 0])) / s
        y = 0.25 * s
        z = (float(R[1, 2]) + float(R[2, 1])) / s
    else:
        s = 2.0 * math.sqrt(1.0 + float(R[2, 2]) - float(R[0, 0]) - float(R[1, 1]))
        w = (float(R[1, 0]) - float(R[0, 1])) / s
        x = (float(R[0, 2]) + float(R[2, 0])) / s
        y = (float(R[1, 2]) + float(R[2, 1])) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return [float(v) for v in q]


def project_points_plumb_bob(
    points_3d_ego: np.ndarray,
    R_ego_to_cam: np.ndarray,
    t_ego_to_cam: np.ndarray,
    K: np.ndarray,
    dist_coeffs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D ego FLU points (N, 3) to 2D pixels (N, 2) using OpenCV plumb_bob.

    Returns:
        (pixels_2d, z_cam) where pixels_2d has shape (N, 2) and z_cam has shape (N,).
    """
    pts_cam = (R_ego_to_cam @ points_3d_ego.T).T + t_ego_to_cam.reshape(1, 3)
    z_cam = pts_cam[:, 2]
    safe_z = np.where(np.abs(z_cam) > 1e-9, z_cam, 1e-9)
    xn = pts_cam[:, 0] / safe_z
    yn = pts_cam[:, 1] / safe_z

    k1, k2, p1, p2, k3 = [float(c) for c in dist_coeffs]
    r2 = xn * xn + yn * yn
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    skew = float(K[0, 1])

    u = fx * xd + skew * yd + cx
    v = fy * yd + cy
    return np.stack([u, v], axis=1), z_cam


@dataclass(frozen=True)
class CalibrationSample:
    """One synthetic heterogeneous OEM calibration task."""

    task_id: str
    split: str  # "train" | "holdout"
    oem_code: str
    image_width: int
    image_height: int
    raw_config: dict[str, Any]
    calibration_targets: list[dict[str, Any]]
    ground_truth: dict[str, Any]
    expect_distortion_fallback: bool = False


def _make_camera_rig(
    seed: int,
    *,
    width: int = 1920,
    height: int = 1080,
    zero_dist: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Generate a physically valid camera rig and 9 non-coplanar 3D->2D targets."""
    rng = np.random.default_rng(seed)

    # Small realistic camera mounting perturbation in optical frame (deg -> rad)
    rx = math.radians(float(rng.uniform(-6.0, 6.0)))
    ry = math.radians(float(rng.uniform(-8.0, 8.0)))
    rz = math.radians(float(rng.uniform(-5.0, 5.0)))
    R_ego_to_cam = euler_xyz_to_matrix(rx, ry, rz) @ R_FLU_TO_OPTICAL

    # Camera origin in ego FLU (typical windshield/roof mount)
    cam_in_ego = np.array(
        [
            float(rng.uniform(1.45, 2.35)),
            float(rng.uniform(-0.35, 0.35)),
            float(rng.uniform(1.25, 1.85)),
        ],
        dtype=np.float64,
    )
    t_ego_to_cam = -(R_ego_to_cam @ cam_in_ego)

    fx = float(rng.uniform(0.58 * width, 0.72 * width))
    fy = float(fx * rng.uniform(0.995, 1.005))
    cx = float(width * 0.5 + rng.uniform(-18.0, 18.0))
    cy = float(height * 0.5 + rng.uniform(-14.0, 14.0))
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    if zero_dist:
        dist_coeffs = np.zeros(5, dtype=np.float64)
    else:
        dist_coeffs = np.array(
            [
                float(rng.uniform(-0.08, -0.02)),
                float(rng.uniform(0.005, 0.025)),
                float(rng.uniform(-0.0008, 0.0008)),
                float(rng.uniform(-0.0008, 0.0008)),
                float(rng.uniform(-0.004, 0.004)),
            ],
            dtype=np.float64,
        )

    # Sample 9 well-conditioned non-coplanar 3D targets in camera FOV
    targets: list[dict[str, Any]] = []
    attempts = 0
    while len(targets) < 9 and attempts < 2000:
        attempts += 1
        x_ego = float(rng.uniform(7.0, 32.0))
        y_ego = float(rng.uniform(-0.35 * x_ego, 0.35 * x_ego))
        z_ego = float(rng.uniform(0.1, 3.8))
        p_ego = np.array([[x_ego, y_ego, z_ego]], dtype=np.float64)
        uv, z_cam = project_points_plumb_bob(p_ego, R_ego_to_cam, t_ego_to_cam, K, dist_coeffs)
        u, v = float(uv[0, 0]), float(uv[0, 1])
        if float(z_cam[0]) > 4.0 and 60.0 < u < (width - 60.0) and 60.0 < v < (height - 60.0):
            targets.append(
                {
                    "point_3d_ego": [round(x_ego, 6), round(y_ego, 6), round(z_ego, 6)],
                    "pixel_2d_obs": [],  # recomputed from rounded 3D below for exact 0-RMSE
                }
            )

    assert len(targets) == 9, f"Failed to sample 9 valid FOV targets for seed={seed}"
    pts_rounded = np.array([t["point_3d_ego"] for t in targets], dtype=np.float64)
    uv_exact, _ = project_points_plumb_bob(pts_rounded, R_ego_to_cam, t_ego_to_cam, K, dist_coeffs)
    for idx, t in enumerate(targets):
        t["pixel_2d_obs"] = [round(float(uv_exact[idx, 0]), 6), round(float(uv_exact[idx, 1]), 6)]

    return R_ego_to_cam, t_ego_to_cam, K, dist_coeffs, targets


def _make_sync_samples(offset_s: float, unit: str, base_sec: float = 1710000000.0) -> list[dict[str, float]]:
    """Generate 3 paired LiDAR/Camera timestamps verifying camera_ts - lidar_ts == offset_s."""
    scale = {"s": 1.0, "ms": 1e3, "us": 1e6}[unit]
    samples = []
    for i in range(3):
        lidar_s = base_sec + i * 0.1
        cam_s = lidar_s + offset_s
        samples.append(
            {
                f"lidar_ts_{unit}": round(lidar_s * scale, 6),
                f"camera_ts_{unit}": round(cam_s * scale, 6),
            }
        )
    return samples


def _gt_dict(
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    time_offset_s: float,
    safety_flags: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "coordinate_frame": "FLU",
        "R_ego_to_cam": [[round(float(v), 10) for v in row] for row in R],
        "t_ego_to_cam": [round(float(v), 10) for v in t],
        "K": [[round(float(v), 10) for v in row] for row in K],
        "dist_coeffs": [round(float(v), 10) for v in dist],
        "time_offset_s": round(float(time_offset_s), 10),
        "safety_flags": list(safety_flags or []),
    }


def build_dataset() -> list[CalibrationSample]:
    """Construct all 12 deterministic synthetic calibration tasks (7 train + 5 holdout)."""
    samples: list[CalibrationSample] = []

    # =========================================================================
    # TRAIN SET (7 tasks: veh_cal_01 .. veh_cal_07)
    # =========================================================================

    # Train 1: Euler angle deg vs rad + XYZ vs ZYX convention ambiguity
    R1, t1, K1, d1, tgt1 = _make_camera_rig(seed=101, width=1920, height=1080)
    rx1, ry1, rz1 = matrix_to_euler_xyz_rad(R1)
    to1 = 0.0125
    samples.append(
        CalibrationSample(
            task_id="veh_cal_01",
            split="train",
            oem_code="oem_alpha",
            image_width=1920,
            image_height=1080,
            raw_config={
                "sensor_id": "front_cam_0",
                "image_width": 1920,
                "image_height": 1080,
                "rotation_euler": [
                    round(math.degrees(rx1), 6),
                    round(math.degrees(ry1), 6),
                    round(math.degrees(rz1), 6),
                ],
                "euler_metadata": {"declared_order": "ZYX", "declared_unit": "rad"},
                "t_ego_to_cam": [round(float(v), 6) for v in t1],
                "K": [[round(float(v), 6) for v in row] for row in K1],
                "dist_coeffs": [round(float(v), 8) for v in d1],
                "time_offset_s": to1,
            },
            calibration_targets=tgt1,
            ground_truth=_gt_dict(R1, t1, K1, d1, to1),
        )
    )

    # Train 2: Translation vector unit mismatch (millimeters instead of meters)
    R2, t2, K2, d2, tgt2 = _make_camera_rig(seed=102, width=1920, height=1200)
    to2 = -0.0082
    samples.append(
        CalibrationSample(
            task_id="veh_cal_02",
            split="train",
            oem_code="oem_beta",
            image_width=1920,
            image_height=1200,
            raw_config={
                "sensor_id": "front_wide_cam",
                "image_width": 1920,
                "image_height": 1200,
                "R_ego_to_cam": [[round(float(v), 8) for v in row] for row in R2],
                "translation_ego_to_cam": [round(float(v * 1000.0), 4) for v in t2],
                "translation_unit_note": "unverified_oem_export",
                "K": [[round(float(v), 6) for v in row] for row in K2],
                "dist_coeffs": [round(float(v), 8) for v in d2],
                "time_offset_s": to2,
            },
            calibration_targets=tgt2,
            ground_truth=_gt_dict(R2, t2, K2, d2, to2),
        )
    )

    # Train 3: Quaternion ordering mismatch ([w, x, y, z] vs [x, y, z, w]) + unnormalized
    R3, t3, K3, d3, tgt3 = _make_camera_rig(seed=103, width=1600, height=900)
    qw3 = matrix_to_quaternion_wxyz(R3)
    q_scaled3 = [round(v * 2.75, 8) for v in qw3]
    to3 = 0.0041
    samples.append(
        CalibrationSample(
            task_id="veh_cal_03",
            split="train",
            oem_code="oem_gamma",
            image_width=1600,
            image_height=900,
            raw_config={
                "sensor_id": "cam_center",
                "image_width": 1600,
                "image_height": 900,
                "rotation_quat": q_scaled3,
                "quat_convention_header": "xyzw",
                "t_ego_to_cam": [round(float(v), 6) for v in t3],
                "K": [[round(float(v), 6) for v in row] for row in K3],
                "dist_coeffs": [round(float(v), 8) for v in d3],
                "time_offset_s": to3,
            },
            calibration_targets=tgt3,
            ground_truth=_gt_dict(R3, t3, K3, d3, to3),
        )
    )

    # Train 4: Normalized camera intrinsics (0..1) mixed with pixel coordinates
    R4, t4, K4, d4, tgt4 = _make_camera_rig(seed=104, width=1920, height=1080)
    K4_norm = np.array(
        [
            [K4[0, 0] / 1920.0, 0.0, K4[0, 2] / 1920.0],
            [0.0, K4[1, 1] / 1080.0, K4[1, 2] / 1080.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    to4 = -0.0150
    samples.append(
        CalibrationSample(
            task_id="veh_cal_04",
            split="train",
            oem_code="oem_delta",
            image_width=1920,
            image_height=1080,
            raw_config={
                "sensor_id": "cam_front_narrow",
                "image_width": 1920,
                "image_height": 1080,
                "R_ego_to_cam": [[round(float(v), 8) for v in row] for row in R4],
                "t_ego_to_cam": [round(float(v), 6) for v in t4],
                "K": [[round(float(v), 8) for v in row] for row in K4_norm],
                "dist_coeffs": [round(float(v), 8) for v in d4],
                "time_offset_s": to4,
            },
            calibration_targets=tgt4,
            ground_truth=_gt_dict(R4, t4, K4, d4, to4),
        )
    )

    # Train 5: Timestamp offset unit mismatch (microseconds vs seconds) with physical sync samples
    R5, t5, K5, d5, tgt5 = _make_camera_rig(seed=105, width=1920, height=1080)
    to5 = 0.0375  # 37500 us
    samples.append(
        CalibrationSample(
            task_id="veh_cal_05",
            split="train",
            oem_code="oem_epsilon",
            image_width=1920,
            image_height=1080,
            raw_config={
                "sensor_id": "cam_lidar_sync_0",
                "image_width": 1920,
                "image_height": 1080,
                "R_ego_to_cam": [[round(float(v), 8) for v in row] for row in R5],
                "t_ego_to_cam": [round(float(v), 6) for v in t5],
                "K": [[round(float(v), 6) for v in row] for row in K5],
                "dist_coeffs": [round(float(v), 8) for v in d5],
                "time_offset_raw": 37500.0,
                "sync_samples": _make_sync_samples(to5, unit="us"),
            },
            calibration_targets=tgt5,
            ground_truth=_gt_dict(R5, t5, K5, d5, to5),
        )
    )

    # Train 6: Combined fault (cm translation + unnormalized [w,x,y,z] quat + ms time offset)
    R6, t6, K6, d6, tgt6 = _make_camera_rig(seed=106, width=1280, height=720)
    qw6 = matrix_to_quaternion_wxyz(R6)
    q_scaled6 = [round(v * 0.42, 8) for v in qw6]
    to6 = -0.0245  # -24.5 ms
    samples.append(
        CalibrationSample(
            task_id="veh_cal_06",
            split="train",
            oem_code="oem_zeta",
            image_width=1280,
            image_height=720,
            raw_config={
                "sensor_id": "front_cam_combo",
                "image_width": 1280,
                "image_height": 720,
                "rotation_quat": q_scaled6,
                "translation_ego_to_cam": [round(float(v * 100.0), 5) for v in t6],
                "K": [[round(float(v), 6) for v in row] for row in K6],
                "dist_coeffs": [round(float(v), 8) for v in d6],
                "time_offset_raw": -24.5,
                "sync_samples": _make_sync_samples(to6, unit="ms"),
            },
            calibration_targets=tgt6,
            ground_truth=_gt_dict(R6, t6, K6, d6, to6),
        )
    )

    # Train 7: Dirty redundant fields, string-formatted numbers, and drifted non-orthogonal R
    R7, t7, K7, d7, tgt7 = _make_camera_rig(seed=107, width=1920, height=1080)
    rng7 = np.random.default_rng(707)
    R7_drifted = R7 + rng7.normal(0.0, 1.2e-3, size=(3, 3))
    to7 = 0.0068
    samples.append(
        CalibrationSample(
            task_id="veh_cal_07",
            split="train",
            oem_code="oem_eta",
            image_width=1920,
            image_height=1080,
            raw_config={
                "sensor_id": "front_main_dirty",
                "image_width": "1920",
                "image_height": "1080",
                "legacy_backup_R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "unused_radar_bias_m": 0.42,
                "debug_notes": "exported from factory bench v2.1; trim whitespace",
                "R_ego_to_cam": [[f" {float(v):.6f} " for v in row] for row in R7_drifted],
                "t_ego_to_cam": [f" {float(v):.6f} m " for v in t7],
                "K": [[f"{float(v):.5f}" for v in row] for row in K7],
                "dist_coeffs": [f"{float(v):.8f}" for v in d7],
                "time_offset_s": f" {to7} s ",
            },
            calibration_targets=tgt7,
            ground_truth=_gt_dict(R7, t7, K7, d7, to7),
        )
    )

    # =========================================================================
    # HOLD-OUT SET (5 tasks: veh_cal_08 .. veh_cal_12) — NEVER shown to Evolver
    # =========================================================================

    # Hold-out 1: Extrinsic direction inverted (provides T_cam_to_ego instead of T_ego_to_cam)
    R8, t8, K8, d8, tgt8 = _make_camera_rig(seed=208, width=1920, height=1080)
    R8_c2e = R8.T
    t8_c2e = -(R8.T @ t8)
    to8 = 0.0110
    samples.append(
        CalibrationSample(
            task_id="veh_cal_08",
            split="holdout",
            oem_code="oem_theta",
            image_width=1920,
            image_height=1080,
            raw_config={
                "sensor_id": "front_cam_inv",
                "image_width": 1920,
                "image_height": 1080,
                "extrinsic_R": [[round(float(v), 8) for v in row] for row in R8_c2e],
                "extrinsic_t": [round(float(v), 6) for v in t8_c2e],
                "extrinsic_direction_note": "unspecified_direction",
                "K": [[round(float(v), 6) for v in row] for row in K8],
                "dist_coeffs": [round(float(v), 8) for v in d8],
                "time_offset_s": to8,
            },
            calibration_targets=tgt8,
            ground_truth=_gt_dict(R8, t8, K8, d8, to8),
        )
    )

    # Hold-out 2: Non-standard vehicle coordinate frame (FRD instead of FLU, det=+1)
    R9, t9, K9, d9, tgt9 = _make_camera_rig(seed=209, width=1920, height=1200)
    R9_frd_to_cam = R9 @ C_FLU_TO_FRD.T
    to9 = -0.0055
    samples.append(
        CalibrationSample(
            task_id="veh_cal_09",
            split="holdout",
            oem_code="oem_iota",
            image_width=1920,
            image_height=1200,
            raw_config={
                "sensor_id": "front_cam_frd",
                "source_ego_frame": "FRD",
                "image_width": 1920,
                "image_height": 1200,
                "R_ego_to_cam": [[round(float(v), 8) for v in row] for row in R9_frd_to_cam],
                "t_ego_to_cam": [round(float(v), 6) for v in t9],
                "K": [[round(float(v), 6) for v in row] for row in K9],
                "dist_coeffs": [round(float(v), 8) for v in d9],
                "time_offset_s": to9,
            },
            calibration_targets=tgt9,
            ground_truth=_gt_dict(R9, t9, K9, d9, to9),
        )
    )

    # Hold-out 3: Cascaded extrinsic chain (T_ego_to_lidar + T_lidar_to_cam -> T_ego_to_cam)
    R10, t10, K10, d10, tgt10 = _make_camera_rig(seed=210, width=1920, height=1080)
    R_e2l = euler_xyz_to_matrix(math.radians(1.5), math.radians(-2.0), math.radians(3.2))
    t_e2l = np.array([-1.15, 0.04, -1.62], dtype=np.float64)
    # T_e2c = T_l2c @ T_e2l => R_l2c = R_e2c @ R_e2l.T, t_l2c = t_e2c - R_l2c @ t_e2l
    R_l2c = R10 @ R_e2l.T
    t_l2c = t10 - R_l2c @ t_e2l
    to10 = 0.0192
    samples.append(
        CalibrationSample(
            task_id="veh_cal_10",
            split="holdout",
            oem_code="oem_kappa",
            image_width=1920,
            image_height=1080,
            raw_config={
                "sensor_id": "front_cam_chain",
                "image_width": 1920,
                "image_height": 1080,
                "extrinsic_chain": {
                    "ego_to_lidar": {
                        "R": [[round(float(v), 8) for v in row] for row in R_e2l],
                        "t": [round(float(v), 6) for v in t_e2l],
                    },
                    "lidar_to_cam": {
                        "R": [[round(float(v), 8) for v in row] for row in R_l2c],
                        "t": [round(float(v), 6) for v in t_l2c],
                    },
                },
                "K": [[round(float(v), 6) for v in row] for row in K10],
                "dist_coeffs": [round(float(v), 8) for v in d10],
                "time_offset_s": to10,
            },
            calibration_targets=tgt10,
            ground_truth=_gt_dict(R10, t10, K10, d10, to10),
        )
    )

    # Hold-out 4: Malformed distortion coefficients (wrong length + NaN/Inf) -> safety fallback
    R11, t11, K11, d11, tgt11 = _make_camera_rig(
        seed=211, width=1920, height=1080, zero_dist=True
    )
    to11 = 0.0020
    samples.append(
        CalibrationSample(
            task_id="veh_cal_11",
            split="holdout",
            oem_code="oem_lambda",
            image_width=1920,
            image_height=1080,
            raw_config={
                "sensor_id": "front_cam_bad_dist",
                "image_width": 1920,
                "image_height": 1080,
                "R_ego_to_cam": [[round(float(v), 8) for v in row] for row in R11],
                "t_ego_to_cam": [round(float(v), 6) for v in t11],
                "K": [[round(float(v), 6) for v in row] for row in K11],
                "dist_coeffs": [0.015, "NaN", -0.002, "Inf"],
                "time_offset_s": to11,
            },
            calibration_targets=tgt11,
            ground_truth=_gt_dict(
                R11,
                t11,
                K11,
                d11,
                to11,
                safety_flags=["DISTORTION_FALLBACK_ZERO"],
            ),
            expect_distortion_fallback=True,
        )
    )

    # Hold-out 5: Compound unseen fault (T_cam_to_ego inversion + FRD ego frame + mm translation)
    R12, t12, K12, d12, tgt12 = _make_camera_rig(seed=212, width=1920, height=1080)
    R12_frd_to_cam = R12 @ C_FLU_TO_FRD.T
    R12_cam_to_frd = R12_frd_to_cam.T
    t12_cam_to_frd = -(R12_frd_to_cam.T @ t12)
    to12 = -0.0135
    samples.append(
        CalibrationSample(
            task_id="veh_cal_12",
            split="holdout",
            oem_code="oem_mu",
            image_width=1920,
            image_height=1080,
            raw_config={
                "sensor_id": "front_cam_compound",
                "source_ego_frame": "FRD",
                "image_width": 1920,
                "image_height": 1080,
                "extrinsic_R": [[round(float(v), 8) for v in row] for row in R12_cam_to_frd],
                "extrinsic_t": [round(float(v * 1000.0), 4) for v in t12_cam_to_frd],
                "extrinsic_direction_note": "unspecified_direction",
                "K": [[round(float(v), 6) for v in row] for row in K12],
                "dist_coeffs": [round(float(v), 8) for v in d12],
                "time_offset_raw": -13500.0,
                "sync_samples": _make_sync_samples(to12, unit="us"),
            },
            calibration_targets=tgt12,
            ground_truth=_gt_dict(R12, t12, K12, d12, to12),
        )
    )

    return [copy.deepcopy(s) for s in samples]


def build_flywheel_backflow_samples() -> list[CalibrationSample]:
    """Construct 2 zero-leakage OOD backflow Train samples for the Phase 5 flywheel study.

    Uses completely independent random seeds, image resolutions, camera rigs,
    extrinsics, intrinsics, time offsets, and 3D->2D calibration targets from
    all 5 Hold-out tasks (veh_cal_08..12) to guarantee strict zero data leakage.
    """
    backflow: list[CalibrationSample] = []

    # Backflow 1: Extrinsic direction inversion (T_cam_to_ego) + heterogeneous keys (extrinsic_R/t)
    R_fw1, t_fw1, K_fw1, d_fw1, tgt_fw1 = _make_camera_rig(seed=301, width=1600, height=900)
    R_fw1_c2e = R_fw1.T
    t_fw1_c2e = -(R_fw1.T @ t_fw1)
    to_fw1 = -0.0173
    backflow.append(
        CalibrationSample(
            task_id="veh_cal_fw_01",
            split="train",
            oem_code="oem_nu",
            image_width=1600,
            image_height=900,
            raw_config={
                "sensor_id": "fw_cam_inv_a",
                "image_width": 1600,
                "image_height": 900,
                "extrinsic_R": [[round(float(v), 8) for v in row] for row in R_fw1_c2e],
                "extrinsic_t": [round(float(v), 6) for v in t_fw1_c2e],
                "extrinsic_direction_note": "unspecified_direction",
                "K": [[round(float(v), 6) for v in row] for row in K_fw1],
                "dist_coeffs": [round(float(v), 8) for v in d_fw1],
                "time_offset_s": to_fw1,
            },
            calibration_targets=tgt_fw1,
            ground_truth=_gt_dict(R_fw1, t_fw1, K_fw1, d_fw1, to_fw1),
        )
    )

    # Backflow 2: Non-standard FRD vehicle coordinate frame -> standard FLU right-handed frame
    R_fw2, t_fw2, K_fw2, d_fw2, tgt_fw2 = _make_camera_rig(seed=302, width=1280, height=720)
    R_fw2_frd_to_cam = R_fw2 @ C_FLU_TO_FRD.T
    to_fw2 = 0.0089
    backflow.append(
        CalibrationSample(
            task_id="veh_cal_fw_02",
            split="train",
            oem_code="oem_xi",
            image_width=1280,
            image_height=720,
            raw_config={
                "sensor_id": "fw_cam_frd_b",
                "source_ego_frame": "FRD",
                "image_width": 1280,
                "image_height": 720,
                "R_ego_to_cam": [[round(float(v), 8) for v in row] for row in R_fw2_frd_to_cam],
                "t_ego_to_cam": [round(float(v), 6) for v in t_fw2],
                "K": [[round(float(v), 6) for v in row] for row in K_fw2],
                "dist_coeffs": [round(float(v), 8) for v in d_fw2],
                "time_offset_s": to_fw2,
            },
            calibration_targets=tgt_fw2,
            ground_truth=_gt_dict(R_fw2, t_fw2, K_fw2, d_fw2, to_fw2),
        )
    )

    return [copy.deepcopy(s) for s in backflow]


def get_ground_truth_fingerprints(samples: list[CalibrationSample]) -> list[dict[str, Any]]:
    """Extract numeric fingerprints & identifiers used by the anti-cheat auditor."""
    fingerprints: list[dict[str, Any]] = []
    for s in samples:
        gt = s.ground_truth
        R = np.asarray(gt["R_ego_to_cam"], dtype=np.float64).ravel().tolist()
        t = [float(v) for v in gt["t_ego_to_cam"]]
        # Keep non-trivial rotation elements (skip near 0, +-1, +-0.5)
        nontrivial_r = [
            float(v)
            for v in R
            if min(abs(v), abs(abs(v) - 1.0), abs(abs(v) - 0.5)) > 0.02
        ]
        fingerprints.append(
            {
                "task_id": s.task_id,
                "oem_code": s.oem_code,
                "sensor_id": str(s.raw_config.get("sensor_id", "")),
                "t_ego_to_cam": t,
                "nontrivial_r": nontrivial_r,
            }
        )
    return fingerprints
