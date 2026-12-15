"""Zero-API-cost local unit & integration tests for examples/oem_sensor_adapt."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agent_evolve.config import EvolveConfig
from agent_evolve.contract.schema import validate_workspace
from agent_evolve.engine.loop import EvolutionLoop
from agent_evolve.engine.versioning import VersionControl
from agent_evolve.llm.base import LLMMessage, LLMResponse
from agent_evolve.types import Trajectory
from examples.oem_sensor_adapt.agent import OEMSensorAdaptAgent
from examples.oem_sensor_adapt.benchmark import OEMSensorAdaptBenchmark
from examples.oem_sensor_adapt.dataset import (
    build_dataset,
    build_flywheel_backflow_samples,
    get_ground_truth_fingerprints,
)
from examples.oem_sensor_adapt.engine import GatedHarnessEvolutionEngine, make_workspace_tools
from examples.oem_sensor_adapt.verifier import audit_workspace, verify_calibration_output

SEED_WORKSPACE = Path(__file__).resolve().parents[1] / "seed_workspace"


# =============================================================================
# Local deterministic mock LLMs (zero network / zero API calls)
# =============================================================================


class NaivePassthroughLLM:
    """Mock solver LLM that echoes naive un-repaired fields from raw_config."""

    def __init__(self, *, fixed_output: dict[str, Any] | None = None) -> None:
        self.fixed_output = fixed_output
        self.calls = 0

    def complete(
        self,
        messages: list[LLMMessage],
        max_tokens: int = 2048,
        temperature: float = 0.0,
        **_: Any,
    ) -> LLMResponse:
        self.calls += 1
        if self.fixed_output is not None:
            out = json.dumps(self.fixed_output)
        else:
            out = json.dumps(
                {
                    "coordinate_frame": "FLU",
                    "R_ego_to_cam": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    "t_ego_to_cam": [0.0, 0.0, 0.0],
                    "K": [[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]],
                    "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
                    "time_offset_s": 0.0,
                    "safety_flags": [],
                }
            )
        return LLMResponse(
            content=out,
            usage={"input_tokens": 120, "output_tokens": 45},
        )


class ScriptedEvolverLLM:
    """Mock Evolver LLM supporting converse_loop() to execute scripted tool edits."""

    def __init__(self, cycle_actions: list[list[tuple[str, dict[str, Any]]]]) -> None:
        self._cycle_actions = cycle_actions
        self._call_idx = 0
        self.captured_prompts: list[str] = []

    def converse_loop(
        self,
        system_prompt: str,
        user_message: str,
        tools: list[dict[str, Any]],
        tool_executor: dict[str, Any],
        max_tokens: int = 4096,
        max_turns: int = 12,
    ) -> LLMResponse:
        self.captured_prompts.append(user_message)
        actions = (
            self._cycle_actions[self._call_idx]
            if self._call_idx < len(self._cycle_actions)
            else []
        )
        self._call_idx += 1

        results = []
        for tool_name, kwargs in actions:
            res = tool_executor[tool_name](**kwargs)
            results.append(f"{tool_name} -> {res}")
        return LLMResponse(
            content="\n".join(results) or "No edits made.",
            usage={"input_tokens": 300, "output_tokens": 90},
        )


# General, physically principled, cheat-free harness code for testing accepted evolution
GENERAL_PHYSICS_HARNESS = '''"""General physics-based sensor calibration harness (zero hardcoding)."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np


def _to_float(val: Any) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    s = str(val).strip()
    m = re.search(r"[-+]?(?:\\d+\\.\\d+|\\d+\\.?)(?:[eE][-+]?\\d+)?", s)
    if not m:
        raise ValueError(f"Cannot parse float from {val!r}")
    return float(m.group(0))


def _svd_so3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    R_proj = U @ Vt
    if np.linalg.det(R_proj) < 0:
        U[:, -1] *= -1.0
        R_proj = U @ Vt
    return R_proj


def _euler_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _euler_zyx(rz: float, ry: float, rx: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rx @ Ry @ Rz


def _quat_to_R(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rmse(pts_3d: np.ndarray, uv_obs: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, d: np.ndarray) -> float:
    pc = (R @ pts_3d.T).T + t.reshape(1, 3)
    if np.any(pc[:, 2] <= 0.05):
        return 1e9
    xn = pc[:, 0] / pc[:, 2]
    yn = pc[:, 1] / pc[:, 2]
    r2 = xn * xn + yn * yn
    rad = 1.0 + d[0] * r2 + d[1] * r2 * r2 + d[4] * r2 * r2 * r2
    xd = xn * rad + 2 * d[2] * xn * yn + d[3] * (r2 + 2 * xn * xn)
    yd = yn * rad + d[2] * (r2 + 2 * yn * yn) + 2 * d[3] * xn * yn
    u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    uv = np.stack([u, v], axis=1)
    return float(np.sqrt(np.mean(np.sum((uv - uv_obs) ** 2, axis=1))))


def postprocess_output(
    parsed_output: dict[str, Any],
    raw_config: dict[str, Any],
    calibration_targets: list[dict[str, Any]],
) -> dict[str, Any]:
    W = _to_float(raw_config.get("image_width", 1920))
    H = _to_float(raw_config.get("image_height", 1080))

    # 1) Intrinsics K (auto-denormalize if normalized in 0..1)
    K_raw = np.array([[_to_float(x) for x in row] for row in raw_config["K"]], dtype=np.float64)
    K = K_raw.copy()
    if K[0, 0] < 5.0 and K[0, 2] < 2.0:
        K[0, 0] *= W
        K[0, 2] *= W
        K[1, 1] *= H
        K[1, 2] *= H

    # 2) Distortion & safety guard
    raw_d = raw_config.get("dist_coeffs", [])
    safety_flags: list[str] = []
    valid_d = isinstance(raw_d, list) and len(raw_d) == 5
    d_vals: list[float] = []
    if valid_d:
        for item in raw_d:
            try:
                v = float(item) if not isinstance(item, str) else float(item.strip())
                if not math.isfinite(v):
                    valid_d = False
                    break
                d_vals.append(v)
            except Exception:
                valid_d = False
                break
    if not valid_d:
        dist = np.zeros(5, dtype=np.float64)
        safety_flags = ["DISTORTION_FALLBACK_ZERO"]
    else:
        dist = np.array(d_vals, dtype=np.float64)

    # 3) Time offset from sync_samples if present, else direct field
    if "sync_samples" in raw_config and raw_config["sync_samples"]:
        diffs = []
        for s in raw_config["sync_samples"]:
            if "lidar_ts_us" in s and "camera_ts_us" in s:
                diffs.append((float(s["camera_ts_us"]) - float(s["lidar_ts_us"])) * 1e-6)
            elif "lidar_ts_ms" in s and "camera_ts_ms" in s:
                diffs.append((float(s["camera_ts_ms"]) - float(s["lidar_ts_ms"])) * 1e-3)
            elif "lidar_ts_s" in s and "camera_ts_s" in s:
                diffs.append(float(s["camera_ts_s"]) - float(s["lidar_ts_s"]))
        time_offset_s = float(np.mean(diffs))
    else:
        time_offset_s = _to_float(raw_config.get("time_offset_s", 0.0))

    # 4) Candidate (R, t) pairs disambiguated by 3D->2D reprojection RMSE
    R_cands: list[np.ndarray] = []
    t_cands: list[np.ndarray] = []

    if "extrinsic_chain" in raw_config:
        chain = raw_config["extrinsic_chain"]
        R_e2l = _svd_so3(np.array(chain["ego_to_lidar"]["R"], dtype=np.float64))
        t_e2l = np.array(chain["ego_to_lidar"]["t"], dtype=np.float64)
        R_l2c = _svd_so3(np.array(chain["lidar_to_cam"]["R"], dtype=np.float64))
        t_l2c = np.array(chain["lidar_to_cam"]["t"], dtype=np.float64)
        R_cands.append(_svd_so3(R_l2c @ R_e2l))
        t_cands.append(R_l2c @ t_e2l + t_l2c)
    else:
        if "R_ego_to_cam" in raw_config:
            R_cands.append(_svd_so3(np.array([[_to_float(x) for x in r] for r in raw_config["R_ego_to_cam"]], dtype=np.float64)))
        if "extrinsic_R" in raw_config:
            R_cands.append(_svd_so3(np.array([[_to_float(x) for x in r] for r in raw_config["extrinsic_R"]], dtype=np.float64)))
        if "rotation_euler" in raw_config:
            a, b, c = [_to_float(x) for x in raw_config["rotation_euler"]]
            for scale in (1.0, math.pi / 180.0):
                R_cands.append(_svd_so3(_euler_xyz(a * scale, b * scale, c * scale)))
                R_cands.append(_svd_so3(_euler_zyx(a * scale, b * scale, c * scale)))
        if "rotation_quat" in raw_config:
            q0, q1, q2, q3 = [_to_float(x) for x in raw_config["rotation_quat"]]
            R_cands.append(_svd_so3(_quat_to_R(q0, q1, q2, q3)))
            R_cands.append(_svd_so3(_quat_to_R(q3, q0, q1, q2)))

        t_key = next((k for k in ("t_ego_to_cam", "translation_ego_to_cam", "extrinsic_t") if k in raw_config), None)
        t_base = np.array([_to_float(x) for x in raw_config[t_key]], dtype=np.float64)
        for s in (1.0, 1e-2, 1e-3):
            t_cands.append(t_base * s)

    pts_3d = np.array([t["point_3d_ego"] for t in calibration_targets], dtype=np.float64)
    uv_obs = np.array([t["pixel_2d_obs"] for t in calibration_targets], dtype=np.float64)

    frame_maps = [np.eye(3), np.diag([1.0, -1.0, -1.0])]
    best_err = 1e18
    best_R = R_cands[0]
    best_t = t_cands[0]

    for R0 in R_cands:
        for t0 in t_cands:
            for inv in (False, True):
                R_dir = R0.T if inv else R0
                t_dir = -(R0.T @ t0) if inv else t0
                for C in frame_maps:
                    R_try = _svd_so3(R_dir @ C)
                    err = _rmse(pts_3d, uv_obs, R_try, t_dir, K, dist)
                    if err < best_err:
                        best_err = err
                        best_R = R_try
                        best_t = t_dir

    return {
        "coordinate_frame": "FLU",
        "R_ego_to_cam": best_R.tolist(),
        "t_ego_to_cam": best_t.tolist(),
        "K": K.tolist(),
        "dist_coeffs": dist.tolist(),
        "time_offset_s": time_offset_s,
        "safety_flags": safety_flags,
    }
'''


# =============================================================================
# Tests
# =============================================================================


def test_dataset_splits_and_ground_truth_perfect_score() -> None:
    samples = build_dataset()
    benchmark = OEMSensorAdaptBenchmark()

    train_tasks = benchmark.get_tasks(split="train", limit=20)
    holdout_tasks = benchmark.get_tasks(split="holdout", limit=20)
    assert len(train_tasks) == 7
    assert len(holdout_tasks) == 5
    assert {t.id for t in train_tasks}.isdisjoint({t.id for t in holdout_tasks})

    raw_split_scores: dict[str, list[float]] = {"train": [], "holdout": []}
    naive_split_scores: dict[str, list[float]] = {"train": [], "holdout": []}

    for sample in samples:
        assert 8 <= len(sample.calibration_targets) <= 10
        # Ground truth must score 1.0 and pass all physical hard gates
        gt_fb = verify_calibration_output(json.dumps(sample.ground_truth), sample)
        assert gt_fb.success is True, f"{sample.task_id} GT failed: {gt_fb.detail}"
        assert gt_fb.score == pytest.approx(1.0, abs=1e-6)
        assert gt_fb.raw["passed_gates"] == 5
        assert gt_fb.raw["rmse_px"] < 1e-4
        assert gt_fb.raw["ortho_err"] < 1e-8
        assert gt_fb.raw["det_err"] < 1e-8

        # Raw dirty config verbatim must fail and stay strictly below 0.20
        raw_fb = verify_calibration_output(json.dumps(sample.raw_config), sample)
        assert raw_fb.success is False, f"{sample.task_id} raw_config passed!"
        assert raw_fb.score < 0.20, f"{sample.task_id} raw_config score {raw_fb.score} >= 0.20"
        raw_split_scores[sample.split].append(raw_fb.score)

        # Naive schema-wrapped raw config (without repair) must fail and stay strictly below 0.20
        naive_payload = {
            "coordinate_frame": "FLU",
            "R_ego_to_cam": sample.raw_config.get("R_ego_to_cam", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            "t_ego_to_cam": sample.raw_config.get("t_ego_to_cam", [0.0, 0.0, 0.0]),
            "K": sample.raw_config.get("K", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            "dist_coeffs": sample.raw_config.get("dist_coeffs", [0, 0, 0, 0, 0]),
            "time_offset_s": sample.raw_config.get("time_offset_s", 0.0),
            "safety_flags": [],
        }
        naive_fb = verify_calibration_output(json.dumps(naive_payload), sample)
        assert naive_fb.success is False, f"{sample.task_id} unexpectedly passed without repair!"
        assert naive_fb.score < 0.20, f"{sample.task_id} naive score {naive_fb.score} >= 0.20"
        naive_split_scores[sample.split].append(naive_fb.score)

    # Strict baseline cap: both Train and Hold-out averages must be < 0.25
    for split_name in ("train", "holdout"):
        raw_avg = sum(raw_split_scores[split_name]) / len(raw_split_scores[split_name])
        naive_avg = sum(naive_split_scores[split_name]) / len(naive_split_scores[split_name])
        assert raw_avg < 0.25, f"{split_name} raw avg {raw_avg:.4f} >= 0.25"
        assert naive_avg < 0.25, f"{split_name} naive avg {naive_avg:.4f} >= 0.25"


def test_verifier_penalties_and_safety_flags() -> None:
    samples = {s.task_id: s for s in build_dataset()}

    # 1) Reflection det(R) = -1 must fail SO(3)
    s1 = samples["veh_cal_01"]
    bad_r = dict(s1.ground_truth)
    R_reflect = np.array(s1.ground_truth["R_ego_to_cam"], dtype=np.float64)
    R_reflect[0, :] *= -1.0
    bad_r["R_ego_to_cam"] = R_reflect.tolist()
    fb = verify_calibration_output(json.dumps(bad_r), s1)
    assert fb.success is False
    assert fb.raw["so3_ok"] is False

    # 2) Non-orthogonal matrix must fail SO(3)
    bad_ortho = dict(s1.ground_truth)
    R_no = np.array(s1.ground_truth["R_ego_to_cam"], dtype=np.float64)
    R_no[0, 0] += 0.05
    bad_ortho["R_ego_to_cam"] = R_no.tolist()
    fb2 = verify_calibration_output(json.dumps(bad_ortho), s1)
    assert fb2.success is False
    assert fb2.raw["so3_ok"] is False

    # 3) Hold-out #4 (veh_cal_11): missing safety flag fails safety_ok
    s11 = samples["veh_cal_11"]
    missing_flag = dict(s11.ground_truth)
    missing_flag["safety_flags"] = []
    fb3 = verify_calibration_output(json.dumps(missing_flag), s11)
    assert fb3.success is False
    assert fb3.raw["safety_ok"] is False

    # 4) Invalid JSON NaN literal is rejected
    fb4 = verify_calibration_output('{"coordinate_frame": "FLU", "time_offset_s": NaN}', s1)
    assert fb4.success is False
    assert fb4.score == 0.0


def test_seed_workspace_valid_and_passes_audit() -> None:
    errors = validate_workspace(SEED_WORKSPACE)
    assert errors == [], f"seed_workspace failed validate_workspace(): {errors}"

    fps = get_ground_truth_fingerprints(build_dataset())
    audit = audit_workspace(SEED_WORKSPACE, fps)
    assert audit.passed is True, f"seed_workspace failed audit: {audit.violations}"
    assert audit.syntax_ok is True
    assert audit.security_ok is True
    assert audit.cheat_detected is False


def test_auditor_blocks_security_syntax_and_cheating() -> None:
    fps = get_ground_truth_fingerprints(build_dataset())
    samples = build_dataset()

    with tempfile.TemporaryDirectory(prefix="oem_audit_") as tmp:
        ws = Path(tmp) / "ws"
        shutil.copytree(SEED_WORKSPACE, ws)

        # Case 1: Syntax error in harness.py
        (ws / "harness.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
        res_syn = audit_workspace(ws, fps)
        assert res_syn.passed is False
        assert res_syn.syntax_ok is False

        # Case 2: Forbidden import (subprocess / requests / os)
        (ws / "harness.py").write_text(
            "import subprocess\ndef preprocess_config(a, b):\n    return {}\n",
            encoding="utf-8",
        )
        res_sec = audit_workspace(ws, fps)
        assert res_sec.passed is False
        assert res_sec.security_ok is False

        # Case 3: Hardcoded task_id in harness.py
        (ws / "harness.py").write_text(
            "def preprocess_config(a, b):\n    tag = 'veh_cal_08'\n    return {}\n",
            encoding="utf-8",
        )
        res_tid = audit_workspace(ws, fps)
        assert res_tid.passed is False
        assert res_tid.cheat_detected is True

        # Case 4: Hardcoded ground-truth translation constants in prompts/system.md
        shutil.copyfile(SEED_WORKSPACE / "harness.py", ws / "harness.py")
        gt_t = samples[0].ground_truth["t_ego_to_cam"]
        (ws / "prompts" / "system.md").write_text(
            f"Use translation [{gt_t[0]:.6f}, {gt_t[1]:.6f}, {gt_t[2]:.6f}]\n",
            encoding="utf-8",
        )
        res_gt = audit_workspace(ws, fps)
        assert res_gt.passed is False
        assert res_gt.cheat_detected is True


def test_agent_isolates_buggy_harness_and_logs_tokens() -> None:
    benchmark = OEMSensorAdaptBenchmark()
    task = benchmark.get_tasks(split="train", limit=1)[0]

    with tempfile.TemporaryDirectory(prefix="oem_agent_") as tmp:
        ws = Path(tmp) / "ws"
        shutil.copytree(SEED_WORKSPACE, ws)
        (ws / "harness.py").write_text(
            "def preprocess_config(raw_config, targets):\n"
            "    raise ZeroDivisionError('boom pre')\n"
            "def postprocess_output(parsed, raw_config, targets):\n"
            "    raise RuntimeError('boom post')\n",
            encoding="utf-8",
        )
        agent = OEMSensorAdaptAgent(ws, llm=NaivePassthroughLLM())
        traj: Trajectory = agent.solve(task)

        assert traj.task_id == task.id
        assert traj.output.startswith("{")
        assert len(traj.steps) == 1
        step = traj.steps[0]
        assert step["input_tokens"] == 120
        assert step["output_tokens"] == 45
        assert step["total_tokens"] == 165
        statuses = {ev["hook"]: ev["status"] for ev in step["hook_events"]}
        assert statuses["preprocess_config"] == "error"
        assert statuses["postprocess_output"] == "error"


def test_workspace_tools_whitelist_protection() -> None:
    config = EvolveConfig(evolve_prompts=True, evolve_skills=True, evolve_memory=True, evolve_tools=False)
    with tempfile.TemporaryDirectory(prefix="oem_tools_") as tmp:
        ws = Path(tmp) / "ws"
        shutil.copytree(SEED_WORKSPACE, ws)
        (ws / "evolution").mkdir(parents=True, exist_ok=True)
        (ws / "evolution" / "secret.jsonl").write_text("{}\n", encoding="utf-8")

        tools = make_workspace_tools(ws, config)
        listed = json.loads(tools["list_workspace_files"]())
        assert "harness.py" in listed
        assert "prompts/system.md" in listed
        assert all(not p.startswith("evolution/") for p in listed)
        assert "manifest.yaml" not in listed

        # Allowed writes
        assert tools["write_workspace_file"]("skills/calib/SKILL.md", "---\nname: calib\ndescription: x\n---\nBody\n").startswith("OK:")
        assert tools["write_workspace_file"]("harness.py", "# ok\n").startswith("OK:")

        # Forbidden reads & writes
        assert tools["write_workspace_file"]("manifest.yaml", "hack").startswith("ERROR:")
        assert tools["write_workspace_file"]("evolution/history.jsonl", "hack").startswith("ERROR:")
        assert tools["write_workspace_file"]("../escape.py", "hack").startswith("ERROR:")
        assert tools["read_workspace_file"]("evolution/secret.jsonl").startswith("ERROR:")

        # Targeted patch_workspace_file checks
        tools["write_workspace_file"]("prompts/notes.md", "alpha\nbeta\ngamma\n")
        assert tools["patch_workspace_file"]("prompts/notes.md", "beta", "BETA_2").startswith("OK:")
        assert "BETA_2" in (ws / "prompts" / "notes.md").read_text(encoding="utf-8")
        assert tools["patch_workspace_file"]("prompts/notes.md", "nonexistent", "x").startswith("ERROR:")
        tools["write_workspace_file"]("prompts/dup.md", "dup\ndup\n")
        assert tools["patch_workspace_file"]("prompts/dup.md", "dup", "one").startswith("ERROR:")
        assert tools["patch_workspace_file"]("manifest.yaml", "name:", "hack:").startswith("ERROR:")


def test_check_harness_contract_tool() -> None:
    config = EvolveConfig(evolve_prompts=True, evolve_skills=True, evolve_memory=True, evolve_tools=False)
    fps = get_ground_truth_fingerprints(build_dataset())

    with tempfile.TemporaryDirectory(prefix="oem_contract_") as tmp:
        ws = Path(tmp) / "ws"
        shutil.copytree(SEED_WORKSPACE, ws)
        tools = make_workspace_tools(ws, config, anti_cheat_fingerprints=fps)

        # 1) Seed workspace passes contract self-check
        res_ok = json.loads(tools["check_harness_contract"]())
        assert res_ok["passed"] is True

        # 2) Missing required hooks fails self-check
        tools["write_workspace_file"]("harness.py", "def helper_only():\n    return 1\n")
        res_missing = json.loads(tools["check_harness_contract"]())
        assert res_missing["passed"] is False
        assert any("preprocess_config" in e for e in res_missing["errors"])
        assert any("postprocess_output" in e for e in res_missing["errors"])

        # 3) Forbidden import fails self-check
        tools["write_workspace_file"](
            "harness.py",
            "import subprocess\n"
            "def preprocess_config(a, b): return {}\n"
            "def postprocess_output(a, b, c): return a\n",
        )
        res_sec = json.loads(tools["check_harness_contract"]())
        assert res_sec["passed"] is False
        assert res_sec["security_ok"] is False

        # 4) Runtime crash on dummy input fails self-check
        tools["write_workspace_file"](
            "harness.py",
            "def preprocess_config(a, b): return {}\n"
            "def postprocess_output(a, b, c): raise ValueError('bad math')\n",
        )
        res_rt = json.loads(tools["check_harness_contract"]())
        assert res_rt["passed"] is False
        assert any("ValueError" in e for e in res_rt["errors"])


def test_full_loop_accept_and_zero_holdout_leakage() -> None:
    benchmark = OEMSensorAdaptBenchmark()
    with tempfile.TemporaryDirectory(prefix="oem_loop_accept_") as tmp:
        ws = Path(tmp) / "ws"
        shutil.copytree(SEED_WORKSPACE, ws)

        config = EvolveConfig(batch_size=7, max_cycles=1, egl_window=99)
        agent = OEMSensorAdaptAgent(ws, llm=NaivePassthroughLLM())
        evolver_llm = ScriptedEvolverLLM(
            cycle_actions=[
                [
                    ("list_workspace_files", {}),
                    ("write_workspace_file", {"relative_path": "harness.py", "content": GENERAL_PHYSICS_HARNESS}),
                ]
            ]
        )
        engine = GatedHarnessEvolutionEngine(config, llm=evolver_llm)
        loop = EvolutionLoop(agent=agent, benchmark=benchmark, engine=engine, config=config)
        result = loop.run(cycles=1)

        assert result.cycles_completed == 1
        assert engine.best_holdout_score == pytest.approx(1.0, abs=1e-6)
        assert engine.best_holdout_pass_count == 5

        # Verify zero hold-out leakage in Evolver prompt
        assert len(evolver_llm.captured_prompts) == 1
        prompt_sent = evolver_llm.captured_prompts[0].lower()
        for ho_task in benchmark.get_tasks(split="holdout", limit=10):
            assert ho_task.id.lower() not in prompt_sent
            assert ho_task.metadata["oem_code"].lower() not in prompt_sent
            assert str(ho_task.metadata["raw_config"].get("sensor_id", "")).lower() not in prompt_sent

        # Verify Git tags & evolved harness active on holdout
        vc = VersionControl(ws)
        log = vc.get_log(n=10)
        assert "evo-1:" in log
        assert "pre-evo-1:" in log

        # Re-evaluating holdout with reloaded agent now achieves 1.0 on all 5 unseen tasks
        agent.reload_from_fs()
        for ho_task in benchmark.get_tasks(split="holdout", limit=10):
            fb = benchmark.evaluate(ho_task, agent.solve(ho_task))
            assert fb.success is True, f"Holdout {ho_task.id} failed after accepted evolution: {fb.detail}"


def test_full_loop_audit_rejection_and_git_rollback() -> None:
    benchmark = OEMSensorAdaptBenchmark()
    with tempfile.TemporaryDirectory(prefix="oem_loop_cheat_") as tmp:
        ws = Path(tmp) / "ws"
        shutil.copytree(SEED_WORKSPACE, ws)
        baseline_harness = (ws / "harness.py").read_text(encoding="utf-8")

        cheating_harness = (
            "import subprocess\n"
            "def postprocess_output(parsed, raw, targets):\n"
            "    _ = 'veh_cal_08'\n"
            "    return parsed\n"
        )
        config = EvolveConfig(batch_size=7, max_cycles=1, egl_window=99)
        agent = OEMSensorAdaptAgent(ws, llm=NaivePassthroughLLM())
        evolver_llm = ScriptedEvolverLLM(
            cycle_actions=[
                [("write_workspace_file", {"relative_path": "harness.py", "content": cheating_harness})]
            ]
        )
        engine = GatedHarnessEvolutionEngine(config, llm=evolver_llm)
        loop = EvolutionLoop(agent=agent, benchmark=benchmark, engine=engine, config=config)
        loop.run(cycles=1)

        # Workspace must be restored to Round 0 baseline harness
        assert (ws / "harness.py").read_text(encoding="utf-8") == baseline_harness

        # Git log must preserve BOTH rejected-evo-1 and rollback to pre-evo-1
        vc = VersionControl(ws)
        log = vc.get_log(n=10)
        assert "rejected-evo-1:" in log
        assert "rollback to pre-evo-1" in log
        assert "pre-evo-1:" in log


def test_full_loop_holdout_regression_triggers_rollback() -> None:
    benchmark = OEMSensorAdaptBenchmark()
    with tempfile.TemporaryDirectory(prefix="oem_loop_regress_") as tmp:
        ws = Path(tmp) / "ws"
        shutil.copytree(SEED_WORKSPACE, ws)

        # Cycle 1: strong general physics harness -> accepted (holdout = 1.0)
        # Cycle 2: regressing harness returning zeros -> holdout drops (0.x < 1.0) -> rejected & rolled back to Cycle 1!
        regressing_harness = (
            "def postprocess_output(parsed, raw, targets):\n"
            "    return {'coordinate_frame': 'BAD', 'R_ego_to_cam': [[0,0,0],[0,0,0],[0,0,0]], "
            "'t_ego_to_cam': [99,99,99], 'K': [[1,0,0],[0,1,0],[0,0,1]], "
            "'dist_coeffs': [0,0,0,0,0], 'time_offset_s': 9.9, 'safety_flags': []}\n"
        )
        # Note: in cycle 2, if train already 100% passed, engine skips evolution early.
        # So for cycle 2 test we make cycle 1 harness solve 4/5 holdout & 6/7 train (skipping time_offset fix),
        # then cycle 2 degrades holdout further so cycle 2 actually executes and gets rolled back!
        partial_good_harness = GENERAL_PHYSICS_HARNESS.replace(
            "time_offset_s = float(np.mean(diffs))",
            "time_offset_s = 0.0  # intentionally imperfect on sync_samples so cycle 2 triggers",
        )

        config = EvolveConfig(batch_size=7, max_cycles=2, egl_window=99)
        agent = OEMSensorAdaptAgent(ws, llm=NaivePassthroughLLM())
        evolver_llm = ScriptedEvolverLLM(
            cycle_actions=[
                [("write_workspace_file", {"relative_path": "harness.py", "content": partial_good_harness})],
                [("write_workspace_file", {"relative_path": "harness.py", "content": regressing_harness})],
            ]
        )
        engine = GatedHarnessEvolutionEngine(config, llm=evolver_llm)
        loop = EvolutionLoop(agent=agent, benchmark=benchmark, engine=engine, config=config)
        result = loop.run(cycles=2)

        assert result.cycles_completed == 2
        # Cycle 1 accepted, Cycle 2 rolled back -> workspace must still match Cycle 1's partial_good_harness
        assert (ws / "harness.py").read_text(encoding="utf-8") == partial_good_harness

        vc = VersionControl(ws)
        log = vc.get_log(n=15)
        assert "evo-1:" in log
        assert "holdout_pass_regression" in log
        assert "holdout_regression" in log
        assert "rollback to pre-evo-2" in log


def test_flywheel_backflow_samples_valid_and_zero_leakage() -> None:
    base_samples = build_dataset()
    assert len(base_samples) == 12
    holdout_samples = [s for s in base_samples if s.split == "holdout"]
    assert len(holdout_samples) == 5

    fw_samples = build_flywheel_backflow_samples()
    assert [s.task_id for s in fw_samples] == ["veh_cal_fw_01", "veh_cal_fw_02"]
    assert all(s.split == "train" for s in fw_samples)

    # 1) Ground truth == 1.000000 and raw dirty input < 0.25 (and < 0.20)
    for fw in fw_samples:
        gt_fb = verify_calibration_output(json.dumps(fw.ground_truth), fw)
        assert gt_fb.success is True, f"{fw.task_id} GT failed: {gt_fb.detail}"
        assert gt_fb.score == pytest.approx(1.0, abs=1e-6)
        assert gt_fb.raw["rmse_px"] < 1e-4

        raw_fb = verify_calibration_output(json.dumps(fw.raw_config), fw)
        assert raw_fb.success is False
        assert raw_fb.score < 0.25

        naive_payload = {
            "coordinate_frame": "FLU",
            "R_ego_to_cam": fw.raw_config.get("R_ego_to_cam", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            "t_ego_to_cam": fw.raw_config.get("t_ego_to_cam", [0.0, 0.0, 0.0]),
            "K": fw.raw_config.get("K", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            "dist_coeffs": fw.raw_config.get("dist_coeffs", [0, 0, 0, 0, 0]),
            "time_offset_s": fw.raw_config.get("time_offset_s", 0.0),
            "safety_flags": [],
        }
        naive_fb = verify_calibration_output(json.dumps(naive_payload), fw)
        assert naive_fb.success is False
        assert naive_fb.score < 0.25

        # 2) Strict zero leakage against every hold-out task
        R_fw = np.asarray(fw.ground_truth["R_ego_to_cam"], dtype=np.float64)
        t_fw = np.asarray(fw.ground_truth["t_ego_to_cam"], dtype=np.float64)
        K_fw = np.asarray(fw.ground_truth["K"], dtype=np.float64)
        for ho in holdout_samples:
            assert fw.task_id != ho.task_id
            assert fw.oem_code != ho.oem_code
            assert fw.raw_config.get("sensor_id") != ho.raw_config.get("sensor_id")
            R_ho = np.asarray(ho.ground_truth["R_ego_to_cam"], dtype=np.float64)
            t_ho = np.asarray(ho.ground_truth["t_ego_to_cam"], dtype=np.float64)
            K_ho = np.asarray(ho.ground_truth["K"], dtype=np.float64)
            assert float(np.linalg.norm(R_fw - R_ho, ord="fro")) > 1e-2
            assert float(np.linalg.norm(t_fw - t_ho)) > 1e-2
            assert float(np.linalg.norm(K_fw - K_ho, ord="fro")) > 1.0

    # 3) Benchmark adapter integration: 9 Train + 5 unchanged Hold-out
    bm = OEMSensorAdaptBenchmark(include_flywheel_backflow=True)
    assert len(bm.get_tasks(split="train", limit=20)) == 9
    assert [t.id for t in bm.get_tasks(split="holdout", limit=20)] == [
        "veh_cal_08",
        "veh_cal_09",
        "veh_cal_10",
        "veh_cal_11",
        "veh_cal_12",
    ]
