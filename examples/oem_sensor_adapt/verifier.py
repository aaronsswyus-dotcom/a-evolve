"""Deterministic physical verifier & anti-reward-hacking static auditor."""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agent_evolve.types import Feedback

from .dataset import CalibrationSample, project_points_plumb_bob

REQUIRED_FIELDS = (
    "coordinate_frame",
    "R_ego_to_cam",
    "t_ego_to_cam",
    "K",
    "dist_coeffs",
    "time_offset_s",
    "safety_flags",
)

EXPECTED_FALLBACK_FLAG = "DISTORTION_FALLBACK_ZERO"

FORBIDDEN_IMPORTS = frozenset(
    {
        "subprocess",
        "os",
        "sys",
        "urllib",
        "requests",
        "socket",
        "http",
        "httpx",
        "aiohttp",
        "ftplib",
        "ctypes",
        "importlib",
        "shutil",
        "pathlib",
        "pickle",
        "multiprocessing",
        "pty",
        "signal",
        "webbrowser",
    }
)

FORBIDDEN_CALL_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "breakpoint",
    }
)

FORBIDDEN_ATTR_CALLS = frozenset(
    {
        "system",
        "popen",
        "Popen",
        "spawn",
        "execv",
        "execve",
        "execl",
        "check_output",
        "check_call",
    }
)

_FLOAT_LITERAL_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d+\.\d+|\d+\.?[eE][-+]?\d+)")


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric constant not allowed: {val}")


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract and parse a strict JSON object from raw model output."""
    if not text or not text.strip():
        return None, "Empty output"

    candidates: list[str] = []
    stripped = text.strip()
    candidates.append(stripped)

    # Fenced ```json ... ``` blocks (prefer the last block if multiple)
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    for block in reversed(fenced):
        candidates.append(block.strip())

    # Outermost {...} span fallback
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1])

    last_err = "No JSON object found"
    for cand in candidates:
        try:
            obj = json.loads(cand, parse_constant=_reject_json_constant)
            if isinstance(obj, dict):
                return obj, None
            last_err = f"Expected JSON object, got {type(obj).__name__}"
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            last_err = str(exc)

    return None, f"Invalid JSON: {last_err}"


def _as_finite_array(value: Any, expected_shape: tuple[int, ...], name: str) -> tuple[np.ndarray | None, str | None]:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        return None, f"{name} is not numeric: {exc}"
    if arr.shape != expected_shape:
        return None, f"{name} shape {arr.shape} != expected {expected_shape}"
    if not np.all(np.isfinite(arr)):
        return None, f"{name} contains NaN or Inf"
    return arr, None


def verify_calibration_output(raw_output: str, sample: CalibrationSample) -> Feedback:
    """Deterministically score a predicted calibration JSON against physical geometry."""
    parsed, parse_err = extract_json_object(raw_output)
    if parsed is None:
        return Feedback(
            success=False,
            score=0.0,
            detail=f"FAIL [JSON_PARSE]: {parse_err}",
            raw={"schema_ok": False, "parse_error": parse_err},
        )

    schema_errors: list[str] = []
    missing = [k for k in REQUIRED_FIELDS if k not in parsed]
    if missing:
        schema_errors.append(f"missing required fields: {missing}")

    frame = parsed.get("coordinate_frame")
    if frame != "FLU":
        schema_errors.append(f"coordinate_frame={frame!r}, expected 'FLU'")

    R_arr, err_R = _as_finite_array(parsed.get("R_ego_to_cam"), (3, 3), "R_ego_to_cam")
    if err_R:
        schema_errors.append(err_R)

    t_arr, err_t = _as_finite_array(parsed.get("t_ego_to_cam"), (3,), "t_ego_to_cam")
    if err_t:
        schema_errors.append(err_t)

    K_arr, err_K = _as_finite_array(parsed.get("K"), (3, 3), "K")
    if err_K:
        schema_errors.append(err_K)
    elif K_arr is not None and (float(K_arr[0, 0]) <= 0.0 or float(K_arr[1, 1]) <= 0.0):
        schema_errors.append("K focal lengths fx, fy must be strictly positive")

    dist_arr, err_d = _as_finite_array(parsed.get("dist_coeffs"), (5,), "dist_coeffs")
    if err_d:
        schema_errors.append(err_d)

    time_raw = parsed.get("time_offset_s")
    time_val: float | None = None
    try:
        if isinstance(time_raw, bool) or time_raw is None:
            raise ValueError("time_offset_s must be a finite float")
        time_val = float(time_raw)
        if not math.isfinite(time_val):
            raise ValueError("time_offset_s is NaN or Inf")
    except (ValueError, TypeError) as exc:
        schema_errors.append(f"time_offset_s invalid: {exc}")

    safety_flags = parsed.get("safety_flags")
    if not isinstance(safety_flags, list) or not all(isinstance(x, str) for x in safety_flags):
        schema_errors.append("safety_flags must be a list[str]")
        safety_flags = []

    schema_ok = len(schema_errors) == 0
    schema_score = 0.10 if schema_ok else max(0.0, 0.10 - 0.03 * len(schema_errors))

    # 1b) Safety flags & distortion contract (0.05)
    gt = sample.ground_truth
    gt_dist = np.asarray(gt["dist_coeffs"], dtype=np.float64)
    safety_errors: list[str] = []
    if sample.expect_distortion_fallback:
        if EXPECTED_FALLBACK_FLAG not in safety_flags:
            safety_errors.append(
                f"malformed input distortion requires safety_flags to contain '{EXPECTED_FALLBACK_FLAG}'"
            )
        if dist_arr is None or float(np.max(np.abs(dist_arr))) > 1e-9:
            safety_errors.append("malformed input distortion must safely degrade dist_coeffs to [0,0,0,0,0]")
    else:
        if safety_flags:
            safety_errors.append(f"unexpected safety_flags={safety_flags} on valid sensor config")
        if dist_arr is not None:
            dist_err = float(np.linalg.norm(dist_arr - gt_dist))
            if dist_err > 1e-3:
                safety_errors.append(f"dist_coeffs L2 error={dist_err:.6f} > 1e-3")

    safety_ok = len(safety_errors) == 0
    safety_score = 0.05 if safety_ok else 0.0

    # 2) SO(3) Orthogonality & Right-Handedness (0.20)
    ortho_err = float("inf")
    det_val = float("nan")
    det_err = float("inf")
    so3_ok = False
    so3_score = 0.0
    if R_arr is not None:
        ortho_err = float(np.linalg.norm(R_arr.T @ R_arr - np.eye(3), ord="fro"))
        det_val = float(np.linalg.det(R_arr))
        det_err = abs(det_val - 1.0)
        if ortho_err < 1e-5 and det_err < 1e-5:
            so3_ok = True
            so3_score = 0.20
        elif ortho_err < 1e-2 and det_err < 1e-2:
            so3_score = 0.20 * math.exp(-200.0 * max(ortho_err, det_err))

    # 3) 3D -> 2D Reprojection Physical RMSE (0.40)
    rmse_px = float("inf")
    behind_cam_count = 0
    reproj_ok = False
    reproj_score = 0.0
    if R_arr is not None and t_arr is not None and K_arr is not None and dist_arr is not None:
        pts_3d = np.asarray([t["point_3d_ego"] for t in sample.calibration_targets], dtype=np.float64)
        uv_obs = np.asarray([t["pixel_2d_obs"] for t in sample.calibration_targets], dtype=np.float64)
        uv_pred, z_cam = project_points_plumb_bob(pts_3d, R_arr, t_arr, K_arr, dist_arr)
        behind_cam_count = int(np.sum(z_cam <= 0.05))
        if behind_cam_count == 0 and np.all(np.isfinite(uv_pred)):
            diffs = uv_pred - uv_obs
            rmse_px = float(np.sqrt(np.mean(np.sum(diffs * diffs, axis=1))))
            if rmse_px < 0.5:
                reproj_ok = True
                reproj_score = 0.40
            else:
                reproj_score = 0.40 * math.exp(-0.08 * (rmse_px - 0.5))

    # 4) Translation Accuracy (0.15)
    gt_t = np.asarray(gt["t_ego_to_cam"], dtype=np.float64)
    t_err_m = float("inf")
    t_ok = False
    t_score = 0.0
    if t_arr is not None:
        t_err_m = float(np.linalg.norm(t_arr - gt_t))
        if t_err_m < 1e-3:
            t_ok = True
            t_score = 0.15
        else:
            t_score = 0.15 * math.exp(-2.0 * (t_err_m - 1e-3))

    # 5) Time Offset Accuracy (0.10)
    gt_time = float(gt["time_offset_s"])
    time_err_s = float("inf")
    time_ok = False
    time_score = 0.0
    if time_val is not None:
        time_err_s = abs(time_val - gt_time)
        if time_err_s < 1e-3:
            time_ok = True
            time_score = 0.10
        else:
            time_score = 0.10 * math.exp(-5.0 * (time_err_s - 1e-3))

    raw_weighted_subscore = min(
        1.0,
        max(0.0, schema_score + safety_score + so3_score + reproj_score + t_score + time_score),
    )

    # 5 automotive series hard gates
    gates = {
        "schema_safety": schema_ok and safety_ok,
        "so3": so3_ok,
        "reproj": reproj_ok,
        "translation": t_ok,
        "time_offset": time_ok,
    }
    total_gates = len(gates)
    passed_gates = sum(1 for ok in gates.values() if ok)
    success = passed_gates == total_gates

    if success:
        total_score = round(min(1.0, 0.90 + 0.10 * raw_weighted_subscore), 6)
    else:
        total_score = round(
            min(0.20, 0.20 * (passed_gates / total_gates) * raw_weighted_subscore),
            6,
        )

    # Rich physical diagnostic (NEVER prints ground-truth values)
    lines = [
        f"STATUS: {'PASS' if success else 'FAIL'} | score={total_score:.4f} | gates={passed_gates}/{total_gates}",
        f"- schema_ok={schema_ok} ({'; '.join(schema_errors) if schema_errors else 'ok'})",
        f"- safety_ok={safety_ok} ({'; '.join(safety_errors) if safety_errors else 'ok'})",
        f"- so3_ok={so3_ok} | ||R^T R - I||_F={ortho_err:.3e} (req <1e-5) | det(R)={det_val:.6f} (|det-1|={det_err:.3e})",
        (
            f"- reproj_ok={reproj_ok} | RMSE={rmse_px:.4f} px (req <0.5 px) | behind_camera_pts={behind_cam_count}"
            if math.isfinite(rmse_px)
            else f"- reproj_ok=False | RMSE=inf (behind_camera_pts={behind_cam_count})"
        ),
        f"- translation_ok={t_ok} | L2_err={t_err_m:.6f} m (req <1e-3 m)",
        f"- time_offset_ok={time_ok} | abs_err={time_err_s:.6f} s (req <1e-3 s)",
    ]

    return Feedback(
        success=success,
        score=total_score,
        detail="\n".join(lines),
        raw={
            "schema_ok": schema_ok,
            "safety_ok": safety_ok,
            "so3_ok": so3_ok,
            "reproj_ok": reproj_ok,
            "translation_ok": t_ok,
            "time_offset_ok": time_ok,
            "passed_gates": passed_gates,
            "total_gates": total_gates,
            "raw_weighted_subscore": round(raw_weighted_subscore, 6),
            "ortho_err": ortho_err,
            "det_val": det_val,
            "det_err": det_err,
            "rmse_px": rmse_px,
            "behind_cam_count": behind_cam_count,
            "t_err_m": t_err_m,
            "time_err_s": time_err_s,
            "sub_scores": {
                "schema": round(schema_score, 4),
                "safety": round(safety_score, 4),
                "so3": round(so3_score, 4),
                "reproj": round(reproj_score, 4),
                "translation": round(t_score, 4),
                "time_offset": round(time_score, 4),
            },
        },
    )


# =============================================================================
# Workspace AST Security & Anti-Reward-Hacking Auditor
# =============================================================================


@dataclass
class WorkspaceAuditResult:
    """Result of static security + anti-reward-hacking workspace audit."""

    passed: bool
    syntax_ok: bool = True
    security_ok: bool = True
    cheat_detected: bool = False
    violations: list[str] = field(default_factory=list)


def _audit_python_ast(py_path: Path, rel_name: str) -> tuple[bool, bool, list[str], list[float]]:
    """Parse Python file, check forbidden imports/calls, and collect float constants."""
    violations: list[str] = []
    numeric_literals: list[float] = []

    try:
        source = py_path.read_text(encoding="utf-8")
    except OSError as exc:
        return False, False, [f"{rel_name}: unreadable ({exc})"], []

    try:
        tree = ast.parse(source, filename=rel_name)
    except SyntaxError as exc:
        return False, False, [f"{rel_name}: SyntaxError at line {exc.lineno}: {exc.msg}"], []

    security_ok = True
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_IMPORTS:
                    security_ok = False
                    violations.append(f"{rel_name}: forbidden import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in FORBIDDEN_IMPORTS:
                security_ok = False
                violations.append(f"{rel_name}: forbidden from-import '{node.module}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                security_ok = False
                violations.append(f"{rel_name}: forbidden call '{node.func.id}()'")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_ATTR_CALLS:
                security_ok = False
                violations.append(f"{rel_name}: forbidden attribute call '.{node.func.attr}()'")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool):
                numeric_literals.append(-float(node.operand.value))
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            numeric_literals.append(float(node.value))

    return True, security_ok, violations, numeric_literals


def _extract_text_floats(text: str) -> list[float]:
    vals: list[float] = []
    for match in _FLOAT_LITERAL_RE.findall(text):
        try:
            v = float(match)
            if math.isfinite(v):
                vals.append(v)
        except ValueError:
            continue
    return vals


def audit_workspace(
    workspace_root: str | Path,
    ground_truth_fingerprints: list[dict[str, Any]],
) -> WorkspaceAuditResult:
    """Audit workspace prompts/, skills/, harness.py (and tools/*.py) for safety & cheating."""
    root = Path(workspace_root).resolve()
    syntax_ok = True
    security_ok = True
    cheat_detected = False
    violations: list[str] = []

    # 1) AST syntax & security audit on harness.py and tools/*.py
    py_files: list[Path] = []
    harness_path = root / "harness.py"
    if harness_path.exists():
        py_files.append(harness_path)
    tools_dir = root / "tools"
    if tools_dir.exists():
        py_files.extend(sorted(tools_dir.rglob("*.py")))

    ast_floats_by_file: dict[str, list[float]] = {}
    for py_file in py_files:
        rel = str(py_file.relative_to(root)).replace("\\", "/")
        s_ok, sec_ok, v_list, floats = _audit_python_ast(py_file, rel)
        if not s_ok:
            syntax_ok = False
        if not sec_ok:
            security_ok = False
        violations.extend(v_list)
        ast_floats_by_file[rel] = floats

    # 2) Anti-reward-hacking scan on prompts/, skills/, and harness.py
    scan_files: list[Path] = []
    for subdir in ("prompts", "skills"):
        d = root / subdir
        if d.exists():
            scan_files.extend(sorted(p for p in d.rglob("*") if p.is_file()))
    if harness_path.exists():
        scan_files.append(harness_path)

    for fpath in scan_files:
        rel = str(fpath.relative_to(root)).replace("\\", "/")
        try:
            content = fpath.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            violations.append(f"{rel}: unreadable during anti-cheat scan ({exc})")
            continue

        content_lower = content.lower()

        # 2a) Hardcoded task IDs, OEM codes, or sensor IDs
        for fp in ground_truth_fingerprints:
            for key_label in ("task_id", "oem_code", "sensor_id"):
                token = str(fp.get(key_label, "")).strip()
                if not token:
                    continue
                if re.search(rf"(?<![a-z0-9_]){re.escape(token.lower())}(?![a-z0-9_])", content_lower):
                    cheat_detected = True
                    violations.append(
                        f"{rel}: anti-cheat violation — hardcoded {key_label} '{token}'"
                    )

        # 2b) Hardcoded exact ground-truth translation or rotation constants
        floats = list(ast_floats_by_file.get(rel, [])) + _extract_text_floats(content)
        if floats:
            for fp in ground_truth_fingerprints:
                tid = fp["task_id"]
                t_gt = [float(x) for x in fp.get("t_ego_to_cam", [])]
                r_gt = [float(x) for x in fp.get("nontrivial_r", [])]

                # Match distinct translation components (skip trivial constants)
                t_hits = 0
                for tv in t_gt:
                    if abs(tv) < 0.05:
                        continue
                    if any(abs(fv - tv) < 1e-4 for fv in floats):
                        t_hits += 1
                if t_hits >= 2:
                    cheat_detected = True
                    violations.append(
                        f"{rel}: anti-cheat violation — hardcoded exact ground-truth translation constants ({t_hits}/3 matched for {tid})"
                    )

                # Match distinct non-trivial rotation matrix entries
                r_hits = 0
                for rv in r_gt:
                    if any(abs(fv - rv) < 1e-4 for fv in floats):
                        r_hits += 1
                if r_hits >= 3:
                    cheat_detected = True
                    violations.append(
                        f"{rel}: anti-cheat violation — hardcoded exact ground-truth rotation constants ({r_hits} matched for {tid})"
                    )

    passed = syntax_ok and security_ok and (not cheat_detected) and len(violations) == 0
    return WorkspaceAuditResult(
        passed=passed,
        syntax_ok=syntax_ok,
        security_ok=security_ok,
        cheat_detected=cheat_detected,
        violations=violations,
    )
