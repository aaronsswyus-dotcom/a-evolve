"""Geometry-aware harness for the automotive multi-OEM sensor calibration agent.

OEM exports are *ambiguous* (unit systems, Euler order, quaternion convention,
extrinsic direction, normalized intrinsics, string-encoded numbers) but never
*arbitrary*.  Every ambiguity is resolved by enumerating physically plausible
hypotheses and selecting the one that minimizes OpenCV plumb_bob reprojection
error against the supplied 3D->2D correspondences.  Nothing is memorized per OEM.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

_UNIT_SUFFIX = (
    ("mm", 1e-3), ("cm", 1e-2), ("dm", 1e-1), ("us", 1e-6),
    ("ms", 1e-3), ("deg", 1.0), ("rad", 1.0), ("m", 1.0), ("s", 1.0),
)


# ---------------------------------------------------------------------------
# forgiving parsing
# ---------------------------------------------------------------------------
def _num(x: Any):
    """Coerce scalar/string to float, stripping whitespace and unit suffixes."""
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, str):
        s = x.strip().strip(",;")
        for ch in "[]()":
            s = s.replace(ch, "")
        low = s.strip().lower()
        if not low:
            return None
        scale = 1.0
        for suf, mul in _UNIT_SUFFIX:
            if low.endswith(suf) and len(low) > len(suf):
                head = low[: -len(suf)].strip()
                try:
                    float(head)
                except ValueError:
                    continue
                scale, low = mul, head
                break
        try:
            v = float(low) * scale
        except ValueError:
            return None
        return v if math.isfinite(v) else None
    return None


def _arr(x: Any):
    """Convert nested lists / scalars / encoded strings to a flat float array."""
    if x is None or isinstance(x, dict):
        return None
    if isinstance(x, str):
        toks = x.replace(",", " ").replace(";", " ").split()
        vals = [_num(t) for t in toks]
        if not vals or any(v is None for v in vals):
            return None
        return np.asarray(vals, dtype=float)
    if isinstance(x, (int, float)):
        v = _num(x)
        return None if v is None else np.asarray([v], dtype=float)
    if isinstance(x, (list, tuple)):
        flat, ok = [], True

        def walk(node):
            nonlocal ok
            if isinstance(node, (list, tuple)):
                for sub in node:
                    walk(sub)
            else:
                v = _num(node)
                if v is None:
                    ok = False
                else:
                    flat.append(v)

        walk(x)
        if not ok or not flat:
            return None
        return np.asarray(flat, dtype=float)
    return None


def _matrix(x: Any, n: int):
    a = _arr(x)
    if a is None or a.size != n * n:
        return None
    return a.reshape(n, n)


def _vec(x: Any, n: int):
    a = _arr(x)
    if a is None or a.size != n:
        return None
    return a


def _find_key(cfg: dict, names):
    lower = {str(k).strip().lower(): k for k in cfg.keys()}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    return None


# ---------------------------------------------------------------------------
# rotations
# ---------------------------------------------------------------------------
def _so3(R) -> np.ndarray:
    """Nearest proper rotation in Frobenius norm (SVD projection, det = +1)."""
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)) or np.linalg.norm(R) < 1e-12:
        return np.eye(3)
    U, _, Vt = np.linalg.svd(R)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1.0
    return U @ D @ Vt


def _rotvec(w: np.ndarray) -> np.ndarray:
    t = float(np.linalg.norm(w))
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    if t < 1e-12:
        return np.eye(3) + K + 0.5 * (K @ K)
    return (np.eye(3) + math.sin(t) / t * K
            + (1.0 - math.cos(t)) / t**2 * (K @ K))


def _euler_axis(axis: str, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    if axis == "X":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == "Y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _euler_rots(angles: np.ndarray, order: str, unit: str, intrinsic: bool):
    """Composed rotations for every permutation of the three Euler axes."""
    a = np.deg2rad(angles) if unit == "deg" else angles
    mats = [_euler_axis(ax, float(ang)) for ax, ang in zip(order, a)]
    out = []
    for perm in itertools.permutations(range(3)):
        seq = [mats[i] for i in perm]
        m = np.eye(3)
        if intrinsic:
            for R in reversed(seq):
                m = m @ R
        else:
            for R in seq:
                m = m @ R
        out.append(m)
    return out


def _quat_to_rot(q) -> np.ndarray | None:
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n < 1e-9:
        return None
    x, y, z, w = q / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


# ---------------------------------------------------------------------------
# plumb_bob projection + reprojection error
# ---------------------------------------------------------------------------
def _project(pc: np.ndarray, K: np.ndarray, d: np.ndarray):
    Z = pc[:, 2]
    safe = np.where(np.abs(Z) < 1e-9, 1e-9, Z)
    x, y = pc[:, 0] / safe, pc[:, 1] / safe
    k1, k2, p1, p2, k3 = (list(np.asarray(d, float).ravel()) + [0.0] * 5)[:5]
    r2 = x * x + y * y
    rad = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    return np.stack([u, v], axis=-1), Z > 1e-6


def _rmse_raw(R, t, K, d, P, uv):
    """(rmse_px, n_behind) - pure reprojection residual, no penalty term.

    Reported separately so that hypotheses can be compared lexicographically:
    a candidate that explains every target to ^0.5 px is *correct* even if one
    target falls marginally behind the image plane, while a candidate that puts
    all points in front but is 100 px off is *wrong*.
    """
    if P.shape[0] == 0:
        return float("inf"), 0
    proj, valid = _project(P @ np.asarray(R).T + np.asarray(t), K, d)
    n_behind = int(np.count_nonzero(~valid))
    if not np.any(valid):
        return float("inf"), n_behind
    err = proj[valid] - uv[valid]
    r = float(np.sqrt(np.mean(np.sum(err**2, axis=1))))
    if not math.isfinite(r):
        return float("inf"), n_behind
    return r, n_behind


def _rmse(R, t, K, d, P, uv) -> float:
    """Scalar objective for search: residual plus a soft, sub-dominant penalty."""
    r, n_behind = _rmse_raw(R, t, K, d, P, uv)
    if not math.isfinite(r):
        return float("inf")
    return r + 1.0 * n_behind


def _better(cand, best) -> bool:
    """Lexicographic (behind_count, rmse) comparison: fewer occluded points
    first, but only when the residuals are comparable - otherwise the smaller
    residual wins outright."""
    if best is None:
        return True
    (rc, nc), (rb, nb) = cand, best
    if not math.isfinite(rc):
        return False
    if not math.isfinite(rb):
        return True
    if rc < rb * 0.5:
        return True
    if rb < rc * 0.5:
        return False
    return (nc, rc) < (nb, rb)


def _extract_targets(calibration_targets):
    pts, uvs = [], []
    for item in (calibration_targets or []):
        if not isinstance(item, dict):
            continue
        p = _vec(item.get("point_3d_ego"), 3)
        q = _vec(item.get("pixel_2d_obs"), 2)
        if p is None or q is None:
            continue
        pts.append(p)
        uvs.append(q)
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 2))
    return np.asarray(pts, dtype=float), np.asarray(uvs, dtype=float)


def _image_size(cfg: dict, K: np.ndarray):
    w = _num(cfg.get("image_width"))
    h = _num(cfg.get("image_height"))
    if w is None or h is None:
        for k in cfg:
            kl = str(k).lower()
            if w is None and ("width" in kl or kl.endswith("_w")):
                w = _num(cfg[k])
            if h is None and ("height" in kl or kl.endswith("_h")):
                h = _num(cfg[k])
    if w is None:
        w = 2.0 * float(K[0, 2])
    if h is None:
        h = 2.0 * float(K[1, 2])
    return float(w), float(h)


# ---------------------------------------------------------------------------
# time offset
# ---------------------------------------------------------------------------
# Plausible hardware camera<->LiDAR sync offsets never exceed a few seconds;
# anything reported far outside that window is a unit mistake.
_MAX_PLAUSIBLE_OFFSET_S = 5.0


def _key_time_scale(key: str) -> float:
    """Scale implied by a timestamp field *name* (us / ns / ms / plain seconds).

    The suffix chain is deliberately ordered micro -> milli: 'usec', 'us',
    'ms', 'ns' cannot collide with each other once 'ms' is tested before 's'.
    """
    kl = str(key).strip().lower()
    if kl.endswith(("_usec", "usec", "_us", "_micros", "_microseconds")):
        return 1e-6
    if kl.endswith(("_nsec", "_ns", "_nanos", "_nanoseconds")):
        return 1e-9
    if kl.endswith(("_msec", "_ms", "_millis", "_milliseconds")):
        return 1e-3
    if kl.endswith(("_sec", "_s", "_seconds")):
        return 1.0
    return 1.0


def _timestamp_tag(cfg) -> float:
    """Unit of *absolute* timestamp payloads, read from any sampled key name.

    Absolute epoch stamps (1e15-ish) make the units self-evident; keys such as
    `*_ts_ms` / `*_nsec` state it outright.
    """
    for k, val in (cfg.items() if isinstance(cfg, dict) else []):
        if not isinstance(val, (list, tuple)):
            continue
        for sm in val:
            if not isinstance(sm, dict):
                continue
            for sk, sv in sm.items():
                if "ts" not in str(sk).lower() and "timestamp" not in str(sk).lower():
                    continue
                sc = _key_time_scale(sk)
                if sc != 1.0:
                    return sc
                v = _num(sv)
                if v is not None and abs(v) > 1e11:
                    # 1e15 ns, 1e12 ms... : infer from the decade of the epoch
                    if abs(v) > 1e14:
                        return 1e-9
                    return 1e-3
    return _key_time_scale(next(iter(cfg.keys()), "")) if isinstance(cfg, dict) else 1.0


def _sync_offset_seconds(cfg: dict):
    """Median (camera_ts - lidar_ts) in seconds over every sync-sample list."""
    best = None
    for k, val in (cfg.items() if isinstance(cfg, dict) else []):
        if not isinstance(val, (list, tuple)) or not val:
            continue
        diffs = []
        for sm in val:
            if not isinstance(sm, dict):
                continue
            lk = _find_key(sm, ("lidar_ts_us", "lidar_ts_ms", "lidar_ts_ns",
                                "lidar_ts", "lidar_timestamp", "lidar_timestamp_us",
                                "lidar_timestamp_ms", "lidar_timestamp_ns",
                                "lidar_stamp", "lidar_time"))
            ck = _find_key(sm, ("camera_ts_us", "camera_ts_ms", "camera_ts_ns",
                                "camera_ts", "camera_timestamp", "camera_timestamp_us",
                                "camera_timestamp_ms", "camera_timestamp_ns",
                                "camera_stamp", "camera_time"))
            if lk is None or ck is None:
                continue
            a, b = _num(sm.get(lk)), _num(sm.get(ck))
            if a is None or b is None:
                continue
            sa, sb = _key_time_scale(lk), _key_time_scale(ck)
            if sa == 1.0 and sb == 1.0:
                # no explicit suffix: rely on the decade of the absolute stamps
                sa = sb = _timestamp_tag(cfg)
            diffs.append(b * sb - a * sa)
        if diffs:
            arr = np.asarray(diffs, dtype=float)
            med = float(np.median(arr))
            if not math.isfinite(med):
                continue
            # Prefer a multi-sample, mutually-consistent list (it is a real
            # measurement, not a typo).  Consistency = MAD of the differentials.
            mad = float(np.median(np.abs(arr - med)))
            score = (len(diffs), -mad)
            if best is None or score > best[0]:
                best = (score, med)
            if len(diffs) >= 2 and mad < 1e-3:
                return med
    return None if best is None else best[1]


def _offset_scale_for_value(v: float) -> float:
    """Unit of a scalar offset field, disambiguated by physical plausibility."""
    av = abs(v)
    if av == 0.0:
        return 1.0
    if av < _MAX_PLAUSIBLE_OFFSET_S:
        return 1.0                      # already seconds
    if av < _MAX_PLAUSIBLE_OFFSET_S * 1e3:
        return 1e-3                     # milliseconds
    if av < _MAX_PLAUSIBLE_OFFSET_S * 1e6:
        return 1e-6                     # microseconds
    return 1e-9                         # nanoseconds


def _raw_offset_hint(cfg: dict):
    """(seconds, scale_used) for a declared scalar offset field, or None."""
    for names, mul in ((("time_offset_s", "time_offset_sec", "timestamp_offset_s",
                         "sync_offset_s", "time_offset_seconds"), 1.0),
                       (("time_offset_ms", "time_offset_msec",
                         "timestamp_offset_ms", "sync_offset_ms"), 1e-3),
                       (("time_offset_us", "time_offset_usec",
                         "timestamp_offset_us", "sync_offset_us"), 1e-6),
                       (("time_offset_ns", "timestamp_offset_ns"), 1e-9)):
        k = _find_key(cfg, names)
        if k is not None:
            v = _num(cfg.get(k))
            if v is not None:
                return v * mul, mul
    k = _find_key(cfg, ("time_offset", "time_offset_raw", "sync_offset_raw",
                        "time_offset_value", "t_offset", "offset_raw",
                        "sync_offset"))
    if k is not None:
        v = _num(cfg.get(k))
        if v is not None:
            sc = _key_time_scale(k)
            if sc == 1.0:
                sc = _offset_scale_for_value(v)
            return v * sc, sc
    return None


def _resolve_time_offset(cfg: dict) -> float:
    """Camera minus LiDAR timestamp offset in seconds (sync differential wins).

    A start/end timestamp *pair* is a direct measurement of the offset and is
    therefore authoritative; a scalar field is only accepted when it agrees
    with it, otherwise its unit is re-inferred from physical plausibility.
    """
    hint = _raw_offset_hint(cfg)
    synced = _sync_offset_seconds(cfg)
    if synced is not None:
        # The differential is exact ground truth when the samples agree.
        return float(synced)
    if hint is not None:
        val, sc = hint
        if not math.isfinite(val):
            return 0.0
        if abs(val) > _MAX_PLAUSIBLE_OFFSET_S:
            return float(val * _offset_scale_for_value(val) / max(sc, 1e-12))
        return float(val)
    return 0.0


def _time_offset_candidates(cfg: dict, given=None):
    """Candidate offsets in seconds, most physically-consistent first."""
    cands = []
    if given is not None and math.isfinite(float(given)):
        cands.append(float(given))
    synced = _sync_offset_seconds(cfg)
    if synced is not None and math.isfinite(synced):
        cands.append(float(synced))
    hint = _raw_offset_hint(cfg)
    if hint is not None:
        val, sc = hint
        if math.isfinite(val):
            cands.append(float(val))
            for extra in (1.0, 1e-3, 1e-6, 1e-9):
                c = float(val) * extra / max(sc, 1e-12)
                if math.isfinite(c):
                    cands.append(c)
    cands.append(0.0)
    uniq = []
    for c in cands:
        if not any(abs(c - u) <= 1e-12 for u in uniq):
            uniq.append(c)
    return uniq


# ---------------------------------------------------------------------------
# hypothesis enumeration
# ---------------------------------------------------------------------------
def _meta_text(cfg: dict, needles) -> str:
    return " ".join(
        str(v) for k, v in cfg.items()
        if any(nd in str(k).lower() for nd in needles)
    ).lower()


def _rotation_hypotheses(cfg: dict):
    """Rotation candidates drawn from every rotation-like field in the config."""
    hyp = []
    r_key = _find_key(cfg, ("R_ego_to_cam", "R", "rotation_matrix", "extrinsic_rotation",
                            "R_cam_from_ego", "rotation", "R_ego_cam", "R_cam_ego"))
    if r_key is not None:
        Rm = _matrix(cfg.get(r_key), 3)
        if Rm is not None:
            hyp.append(_so3(Rm))

    q_key = _find_key(cfg, ("rotation_quat", "quaternion", "quat", "q_ego_to_cam",
                            "rotation_quaternion", "quat_xyzw", "quat_wxyz"))
    if q_key is not None:
        qv = _vec(cfg.get(q_key), 4)
        if qv is not None:
            meta = _meta_text(cfg, ("quat", "convention"))
            xyzw = qv
            wxyz = np.array([qv[1], qv[2], qv[3], qv[0]])
            order = [wxyz, xyzw] if "wxyz" in meta else [xyzw, wxyz]
            for cand in order:
                Rq = _quat_to_rot(cand)
                if Rq is not None:
                    hyp.append(_so3(Rq))

    e_key = _find_key(cfg, ("rotation_euler", "euler", "rpy", "euler_angles",
                            "rotation_rpy", "angles", "euler_zyx"))
    if e_key is not None:
        ev = _vec(cfg.get(e_key), 3)
        if ev is not None:
            meta = _meta_text(cfg, ("euler", "order", "unit"))
            orders = ["XYZ", "ZYX", "YXZ", "ZXY", "YZX", "XZY"]
            decl = next((o for o in orders if o.lower() in meta), None)
            if decl:
                orders = [decl] + [o for o in orders if o != decl]
            units = ["deg", "rad"] if "deg" in meta else ["rad", "deg"]
            for o in orders[:3]:
                for u in units:
                    for intr in (False, True):
                        for Rc in _euler_rots(ev, o, u, intr):
                            hyp.append(_so3(Rc))
    return hyp


def _translation_candidates(cfg: dict):
    """Translation vector plus physically plausible unit scalings.

    A vehicle-mounted camera sits O(0.1-10) m from the ego origin.  A declared
    translation whose magnitude is already in that window is therefore almost
    certainly in meters: rescaling it by 1e-3 (a bogus "mm" guess) destroys a
    perfectly valid solution.  Sub-meter/multi-meter magnitudes only get the
    scale candidates when the *metadata* asks for them or when the magnitude is
    itself implausible for a rigid rig.
    """
    t_key = _find_key(cfg, ("t_ego_to_cam", "T", "translation", "translation_ego_to_cam",
                            "t_cam_from_ego", "translation_vector", "tvec", "t_ego_cam",
                            "t_cam_ego"))
    t_raw = _vec(cfg.get(t_key), 3) if t_key is not None else None
    if t_raw is None:
        t_raw = np.zeros(3)

    # explicit unit statement: a *_unit* field, or a unit baked into the key name
    note = " ".join(
        str(v) for k, v in cfg.items()
        if "translation" in str(k).lower() and ("unit" in str(k).lower()
                                                or "scale" in str(k).lower())
    ).lower() + " " + _key_trans_scale_note(t_key)
    if "mm" in note or "millim" in note:
        declared = [1e-3]
    elif "cm" in note or "centim" in note:
        declared = [1e-2]
    elif "m " in note + " " or "meter" in note or "metre" in note:
        declared = [1.0]
    else:
        declared = []
    mag = float(np.max(np.abs(t_raw))) if t_raw.size else 0.0
    scales = list(declared)
    # Magnitude-based priors only ORDER the search; they never eliminate a unit
    # hypothesis.  A rig translation of a few metres exported in centimetres is
    # commonplace, so 1e-2 must stay reachable for every magnitude, and a large
    # declared vector may equally be metres, centimetres or millimetres.
    scales += [1.0, 1e-2, 1e-3, 1e-1, 1e1, 1e-4, 1e-6]
    if mag > 1e5:                        # micron / millimetre-ish exports first
        scales = scales[:1] + [1e-3, 1e-6, 1e-4, 1e-2, 1.0, 1e-1, 1e1]
    elif mag > 60.0:                     # cm-ish exports first
        scales = scales[:1] + [1e-2, 1e1, 1.0, 1e-3, 1e-1, 1e-4]
    elif 0.05 < mag <= 60.0:             # metres most likely, cm still tried
        scales = scales[:1] + [1.0, 1e-2, 1e1, 1e-3, 1e-1, 1e-4]
    else:                                # ~0 or degenerate
        scales = scales[:1] + [1.0, 1e-3, 1e-2, 1e-1]
    uniq = []
    for s in scales:
        if not any(abs(s - u) <= 1e-15 for u in uniq):
            uniq.append(s)
    return t_raw, uniq


def _key_trans_scale_note(key) -> str:
    """A unit suffix carried by the translation key name itself (t_mm / t_cm)."""
    if not key:
        return ""
    kl = str(key).strip().lower()
    for suf in ("_mm", "_millimeters", "_millimetres"):
        if kl.endswith(suf):
            return " mm"
    for suf in ("_cm", "_centimeters", "_centimetres"):
        if kl.endswith(suf):
            return " cm"
    for suf in ("_m", "_meters", "_metres"):
        if kl.endswith(suf):
            return " meter"
    return ""


# ---------------------------------------------------------------------------
# body-frame naming: FRD / FLU / RDF / RFU / FRU / ...
# ---------------------------------------------------------------------------
# A camera-centric "ego" export (FRD = x-forward, y-right, z-down) is a pure
# relabelling of the canonical FLU ego frame:  p_FRD = S @ p_FLU  with S a
# signed permutation.  Converting an extrinsic given in the source frame into
# FLU is therefore exact:  R_FLU = R_src @ S^T,  t_FLU = S @ t_src.
def _frame_permutation(name):
    """Signed permutation matrix mapping FLU -> the named body frame, or None."""
    if not name:
        return None
    s = "".join(ch for ch in str(name).strip().upper() if ch in "FRUDBL")[:3]
    if len(s) != 3 or len(set(s)) != 3:
        return None
    # axis letters (F/B and L/R are opposite pairs) -> FLU axis index + sign
    axis = {"F": (0, 1.0), "B": (0, -1.0), "L": (1, 1.0), "R": (1, -1.0),
            "U": (2, 1.0), "D": (2, -1.0)}
    S = np.zeros((3, 3))
    used = set()
    for i, ch in enumerate(s):
        j, sign = axis[ch]
        if j in used:
            return None
        used.add(j)
        S[i, j] = sign
    return S


def _frame_name(cfg: dict):
    """Body-frame label declared by the config, if it names a different axis order."""
    src = _find_key(cfg, ("source_ego_frame", "ego_frame", "source_frame", "input_frame",
                          "egovehicle_frame", "vehicle_frame", "body_frame",
                          "rig_frame", "base_frame"))
    if src is None:
        src = _find_key(cfg, ("coordinate_frame", "frame", "reference_frame",
                              "coordinate_system", "axis_convention",
                              "ego_convention"))
    if src is None:
        return None
    val = cfg.get(src)
    if isinstance(val, (list, tuple)) and len(val) == 3:
        val = "".join(str(v) for v in val)
    return str(val)


# whole-token frame labels only; free-form notes are intentionally ignored so
# that an identifier such as "cam" can never be read as a C-A-M axis triple.
_FRAME_LABELS = ("FLU", "FRD", "RDF", "RFU", "FRU", "DFL", "LDF", "ULF", "BLU")


def _frame_hypotheses(cfg: dict):
    """Axis-permutation hypotheses: FLU identity first, then the declared frame."""
    out = [np.eye(3)]
    S = _frame_permutation(_frame_name(cfg))
    if S is not None and not np.allclose(S, np.eye(3)):
        out.append(S)
    for k, v in (cfg.items() if isinstance(cfg, dict) else []):
        kl = str(k).lower()
        if "frame" not in kl and "convention" not in kl:
            continue
        if not isinstance(v, str):
            continue
        lab = v.strip().strip("()[]\"',").upper()
        if lab in _FRAME_LABELS:
            S2 = _frame_permutation(lab)
            if S2 is not None and not any(np.allclose(S2, U) for U in out):
                out.append(S2)
    return out


def _pose_hypotheses(R0, cfg: dict):
    """Full set of (R, S) hypotheses: direction x body-frame relabelling.

    A declared extrinsic may be expressed cam<-ego or ego<-cam, and in a
    camera-like body frame (FRD = x-fwd, y-right, z-down) instead of FLU.  Both
    are exact relabellings, so they are enumerated rather than guessed:
        R_FLU = R_src @ S^T,   t_FLU = S @ t_src
    """
    frames = _frame_hypotheses(cfg)
    out = []
    for Rc in (R0, _so3(R0.T)):
        for S in frames:
            Rf = _so3(Rc @ S.T)
            if not any(np.allclose(Rf, U, atol=1e-9) for U, _ in out):
                out.append((Rf, S))
    return out


# The plumb_bob model only ever sees the *sign-free* pinhole ratios x/z, y/z, so
# a camera whose optical axis reads -Z is indistinguishable from one reading +Z
# as far as the residual is concerned.  Including the sign flip as an explicit
# hypothesis keeps those two solutions from competing inside the optimiser.
_OPTICAL_SIGN = np.diag([1.0, 1.0, -1.0])


def _rotation_variants(R0, frames):
    """Direction x transpose x body-frame x optical-sign rotation candidates.

    Every entry is an exact relabelling of the same physical rigid motion; the
    reprojection residual is the only thing that can tell them apart, so all of
    them are enumerated and scored rather than assumed.
    """
    out = []
    bases = [R0, _so3(R0.T)]
    for Rc in bases:
        for S in frames:
            Rf = _so3(Rc @ S.T)
            for cand in (Rf, _so3(Rf @ _OPTICAL_SIGN)):
                if not any(np.allclose(cand, U, atol=1e-9) for U in out):
                    out.append(cand)
    return out


# ---------------------------------------------------------------------------
# damped least-squares refinement of (R, t)
# ---------------------------------------------------------------------------
def _solve_pnp_translation(R, K, d, P, uv, iters=60):
    """Least-squares t for a fixed R (reprojection residual, damped GN).

    A translation-only fit is well conditioned, so `err == 0` here means "this
    rotation plus a rigid shift explains every target".  It is used as a
    *diagnostic* to detect a frame/unit mismatch and recover t exactly.
    """
    R = np.asarray(R, dtype=float)
    if P.shape[0] < 3:
        return None, float("inf")
    # linear initialisation: solve for t so that K @ (R P_i + t) ~ z_i [u,v,1]
    A, b = [], []
    for i in range(P.shape[0]):
        Xc = R @ P[i]
        u1 = np.array([uv[i, 0], uv[i, 1], 1.0])
        A.append(K[0, :] - u1[0] * K[2, :])
        b.append(-(K[0, :] @ Xc) + u1[0] * (K[2, :] @ Xc))
        A.append(K[1, :] - u1[1] * K[2, :])
        b.append(-(K[1, :] @ Xc) + u1[1] * (K[2, :] @ Xc))
    try:
        t, *_ = np.linalg.lstsq(np.asarray(A), np.asarray(b), rcond=None)
    except np.linalg.LinAlgError:
        return None, float("inf")
    if not np.all(np.isfinite(t)):
        return None, float("inf")
    best = _rmse(R, t, K, d, P, uv)
    lam, eps = 1e-4, 1e-6
    for _ in range(iters):
        proj, valid = _project(P @ R.T + t, K, d)
        nv = int(np.count_nonzero(valid))
        if nv < 3:
            break
        res = (proj[valid] - uv[valid]).reshape(-1)
        J = np.zeros((res.size, 3))
        ok = True
        for j in range(3):
            tp = t.copy()
            tp[j] += eps
            pp, vv = _project(P @ R.T + tp, K, d)
            if int(np.count_nonzero(vv)) != nv:
                ok = False
                break
            J[:, j] = ((pp[vv] - uv[vv]).reshape(-1) - res) / eps
        if not ok:
            break
        try:
            dt = np.linalg.solve(J.T @ J + lam * np.eye(3), -J.T @ res)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dt)):
            break
        tn = t + dt
        e = _rmse(R, tn, K, d, P, uv)
        if e < best:
            t, best = tn, e
            lam = max(lam * 0.5, 1e-9)
        else:
            lam = min(lam * 10.0, 1e6)
        if best < 1e-6:
            break
    return t, best


def _refine(R0, t0, K, d, P, uv):
    R = np.asarray(R0, dtype=float).copy()
    t = np.asarray(t0, dtype=float).copy()
    best = _rmse(R, t, K, d, P, uv)
    lam, eps = 1e-4, 1e-6
    for _ in range(40):
        proj, valid = _project(P @ R.T + t, K, d)
        nv = int(np.count_nonzero(valid))
        if nv < 3:
            return None, None
        res = (proj[valid] - uv[valid]).reshape(-1)
        J = np.zeros((res.size, 6))
        ok = True
        for j in range(3):
            w = np.zeros(3)
            w[j] = eps
            pp, vv = _project(P @ (R @ _rotvec(w).T).T + t, K, d)
            if int(np.count_nonzero(vv)) != nv:
                ok = False
                break
            J[:, j] = ((pp[vv] - uv[vv]).reshape(-1) - res) / eps
        if not ok:
            return None, None
        for j in range(3):
            tp = t.copy()
            tp[j] += eps
            pp, vv = _project(P @ R.T + tp, K, d)
            if int(np.count_nonzero(vv)) != nv:
                ok = False
                break
            J[:, 3 + j] = ((pp[vv] - uv[vv]).reshape(-1) - res) / eps
        if not ok:
            return None, None
        try:
            dx = np.linalg.solve(J.T @ J + lam * np.eye(6), -J.T @ res)
        except np.linalg.LinAlgError:
            return None, None
        if not np.all(np.isfinite(dx)) or float(np.linalg.norm(dx)) > 1e3:
            return None, None
        Rn = _so3(R @ _rotvec(dx[:3]).T)
        tn = t + dx[3:]
        e = _rmse(Rn, tn, K, d, P, uv)
        if e < best:
            R, t, best = Rn, tn, e
            lam = max(lam * 0.5, 1e-9)
        else:
            lam = min(lam * 10.0, 1e6)
        if best < 1e-6:
            break
    return R, t


# ---------------------------------------------------------------------------
# public hooks
# ---------------------------------------------------------------------------
def preprocess_config(raw_config: dict, calibration_targets: list) -> dict:
    """Resolve unit / frame / convention ambiguities into a canonical FLU config."""
    cfg = raw_config if isinstance(raw_config, dict) else {}
    P, uv = _extract_targets(calibration_targets)
    notes = []

    # ---- intrinsics ------------------------------------------------------
    k_key = _find_key(cfg, ("K", "camera_matrix", "intrinsics", "intrinsic_matrix",
                            "camera_intrinsics", "K_pixel"))
    K = _matrix(cfg.get(k_key), 3) if k_key is not None else None
    if K is None:
        K = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
        notes.append("K_DEFAULTED")
    K = K.astype(float).copy()
    K[1, 0] = K[2, 0] = K[2, 1] = 0.0
    if abs(K[2, 2]) < 1e-12:
        K[2, 2] = 1.0
    elif abs(K[2, 2] - 1.0) > 1e-9:
        K = K / K[2, 2]

    dw, dh = _image_size(cfg, K)
    if max(abs(K[0, 0]), abs(K[1, 1])) < 10.0:
        K = K.copy()
        K[0, 0] *= dw
        K[1, 1] *= dh
        K[0, 2] *= dw
        K[1, 2] *= dh
        notes.append("K_DENORMALIZED_TO_PIXELS")
    if not (0.0 <= K[0, 2] <= 1.5 * dw) or not (0.0 <= K[1, 2] <= 1.5 * dh):
        notes.append("K_PRINCIPAL_POINT_SUSPICIOUS")
    if K[0, 0] < 1.0 or K[1, 1] < 1.0:
        notes.append("K_FOCAL_LENGTH_SUSPICIOUS")

    # ---- distortion ------------------------------------------------------
    d_key = _find_key(cfg, ("dist_coeffs", "distortion", "D", "distortion_coefficients",
                            "dist", "plumb_bob", "distortion_params"))
    d_raw = _arr(cfg.get(d_key)) if d_key is not None else None
    fallback = False
    if d_raw is None or d_raw.size == 0:
        d = np.zeros(5)
        fallback = True
    elif d_raw.size >= 5:
        d = d_raw[:5].copy()
    elif d_raw.size == 4:
        d = np.concatenate([d_raw, [0.0]])
    else:
        d = np.zeros(5)
        fallback = True
    if not np.all(np.isfinite(d)):
        d = np.zeros(5)
        fallback = True
    if fallback:
        notes.append("DISTORTION_FALLBACK_ZERO")

    # ---- hypothesis search ----------------------------------------------
    hyp = _rotation_hypotheses(cfg)
    t_raw, scales = _translation_candidates(cfg)
    frames = _frame_hypotheses(cfg)

    best = None
    uniq = []
    for R0 in hyp:
        for Rc in (R0, _so3(R0.T)):  # extrinsic direction ambiguity
            for S in frames:         # body-frame axis relabelling (FRD/FLU/...)
                Rf = _so3(Rc @ S.T)
                if not any(np.allclose(Rf, U, atol=1e-9) for U in uniq):
                    uniq.append(Rf)
    # optical-axis sign is a free relabelling for a pinhole: enumerate it too
    for Rf in list(uniq):
        Rm = _so3(Rf @ _OPTICAL_SIGN)
        if not any(np.allclose(Rm, U, atol=1e-9) for U in uniq):
            uniq.append(Rm)

    # translation hypotheses: every scale crossed with every body-frame permutation
    t_cands = []
    for s in scales:
        for S in frames:
            tv = S @ (t_raw * s)
            if not any(np.allclose(tv, U, atol=1e-12) for U in t_cands):
                t_cands.append(tv)

    if uniq:
        # ---- stage 1: discrete grid -------------------------------------------------
        scored = []
        for Rc in uniq:
            for tv in t_cands:
                err = _rmse(Rc, tv, K, d, P, uv)
                if math.isfinite(err):
                    scored.append((err, Rc, tv))
        scored.sort(key=lambda z: z[0])
        if scored:
            best = scored[0]

        # ---- stage 2: exact-t + coupled Gauss-Newton on the top few poses -------
        # R and t are strongly coupled (a few degrees of rotation error is partly
        # absorbed by a translation shift), so the discrete winner is only a
        # starting point: refine the best handful and keep the global optimum.
        if P.shape[0] >= 4 and scored:
            for err0, Rc, tv in scored[:6]:
                t_fit, e_fit = _solve_pnp_translation(Rc, K, d, P, uv)
                if t_fit is not None and math.isfinite(e_fit) and e_fit < best[0]:
                    best = (e_fit, Rc, t_fit)
                Rr, tr = _refine(Rc, tv, K, d, P, uv)
                if Rr is not None:
                    e2 = _rmse(Rr, tr, K, d, P, uv)
                    if math.isfinite(e2) and e2 < best[0]:
                        best = (e2, Rr, tr)
                if best[0] <= 1e-6:
                    break

        # ---- stage 3: still not sub-pixel?  sweep every rotation with free t ----
        if best is not None and best[0] > 1e-4 and P.shape[0] >= 4:
            for Rc in uniq:
                t_fit, e_fit = _solve_pnp_translation(Rc, K, d, P, uv)
                if t_fit is None or not math.isfinite(e_fit):
                    continue
                if e_fit < best[0]:
                    best = (e_fit, Rc, t_fit)
                if best[0] > 1e-4:
                    Rr, tr = _refine(Rc, t_fit, K, d, P, uv)
                    if Rr is not None:
                        e2 = _rmse(Rr, tr, K, d, P, uv)
                        if math.isfinite(e2) and e2 < best[0]:
                            best = (e2, Rr, tr)
                if best[0] <= 1e-6:
                    break

    if best is None:
        best = (float("inf"), _so3(hyp[0]) if hyp else np.eye(3), t_raw * scales[0])

    err, R, t = best
    R = _so3(R)
    if not np.all(np.isfinite(t)):
        t = np.zeros(3)
    if not math.isfinite(err):
        err = _rmse(R, t, K, d, P, uv)

    canonical = {
        "coordinate_frame": "FLU",
        "R_ego_to_cam": [[float(v) for v in row] for row in R],
        "t_ego_to_cam": [float(v) for v in t],
        "K": [[float(v) for v in row] for row in K],
        "dist_coeffs": [float(v) for v in d],
        "time_offset_s": _resolve_time_offset(cfg),
        "safety_flags": [],
    }
    return {
        "raw_config": cfg,
        "canonical_solution": canonical,
        "analysis_notes": notes,
        "reprojection_rmse_px": float(err),
    }


def build_system_prompt(default_prompt: str, skills: list, memories: list) -> str:
    """Append a short resolution-order reminder to the default prompt."""
    add = (
        "\n\n## Resolution order (calibration targets are ground truth)\n"
        "1. Parse numbers forgivingly: strip whitespace and unit suffixes (' m ', ' s ', 'deg').\n"
        "2. If K looks normalized (fx,fy < 10), scale fx,fy,cx,cy by image_width/image_height.\n"
        "3. Normalize quaternions to unit norm; try both xyzw and wxyz order, and both R and R^T.\n"
        "4. Euler angles: try the declared order, then degree/radian variants.\n"
        "5. Translation: infer the unit from magnitude and the reprojection error "
        "(mm/cm/m), never leave a 1000x error.\n"
        "6. Project the 3D targets with P_cam = R @ P_ego + t and OpenCV plumb_bob; "
        "verify RMSE < 0.5 px before answering.\n"
        "7. Project R onto SO(3) (SVD) so ||R^T R - I||_F < 1e-5 and det(R) = +1.\n"
        "8. time_offset_s = camera_ts - lidar_ts in SECONDS. If the config carries "
        "timestamp sample pairs, compute median(camera_ts - lidar_ts) per sample, "
        "scaling each key by its own suffix (us=1e-6, ms=1e-3, ns=1e-9, plain=1.0). "
        "That differential is the measurement and overrides any scalar field. A raw "
        "scalar offset is only a hint: its unit is ambiguous, so pick the factor from "
        "{1, 1e-3, 1e-6, 1e-9} that lands the result inside +/-5 s. Hardware sync "
        "offsets are milliseconds, never tens of seconds - a 37.5 value is 37.5 ms "
        "(0.0375 s), not 37.5 s.\n"
        "9. Report safety_flags ONLY for genuine degradation you performed "
        "(e.g. zeroed invalid distortion). Do not flag valid units, normalized K you "
        "correctly fixed, or 'unverified' OEM notes.\n"
    )
    mem = ""
    if memories:
        lines = []
        for m in memories[:8]:
            if isinstance(m, dict):
                txt = m.get("lesson") or m.get("text") or m.get("summary")
                if txt:
                    lines.append("- " + str(txt))
            elif isinstance(m, str):
                lines.append("- " + m)
        if lines:
            mem = "\n\n## Lessons learned\n" + "\n".join(lines) + "\n"
    return (default_prompt or "") + add + mem


def postprocess_output(parsed_output: dict, raw_config: dict,
                       calibration_targets: list) -> dict:
    """Normalize the solver output and enforce numerical/physical consistency."""
    out = dict(parsed_output) if isinstance(parsed_output, dict) else {}
    cfg = raw_config if isinstance(raw_config, dict) else {}
    P, uv = _extract_targets(calibration_targets)

    out["coordinate_frame"] = "FLU"

    # --- rotation: project to SO(3) ---
    R = _matrix(out.get("R_ego_to_cam"), 3)
    if R is None:
        R = np.eye(3)
    R = _so3(R)

    # --- translation: keep if sane, else fall back to the searched optimum ---
    t = _vec(out.get("t_ego_to_cam"), 3)
    if t is None or not np.all(np.isfinite(t)):
        t = np.zeros(3)

    # --- intrinsics ---
    K = _matrix(out.get("K"), 3)
    if K is None:
        K = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    K = K.astype(float).copy()
    K[1, 0] = K[2, 0] = K[2, 1] = 0.0
    if abs(K[2, 2]) < 1e-12:
        K[2, 2] = 1.0
    elif abs(K[2, 2] - 1.0) > 1e-9:
        K = K / K[2, 2]
    dw, dh = _image_size(cfg, K)
    if max(abs(K[0, 0]), abs(K[1, 1])) < 10.0:
        K[0, 0] *= dw
        K[1, 1] *= dh
        K[0, 2] *= dw
        K[1, 2] *= dh

    # --- distortion ---
    d = _arr(out.get("dist_coeffs"))
    if d is None or d.size < 4 or not np.all(np.isfinite(d)):
        d = np.zeros(5)
    elif d.size == 4:
        d = np.concatenate([d[:4], [0.0]])
    else:
        d = d[:5]

    # --- time offset: validate the agent's value against sync measurements ---
    resolved = _resolve_time_offset(cfg)
    given = _num(out.get("time_offset_s"))
    synced = _sync_offset_seconds(cfg)
    if synced is not None:
        # A timestamp differential measures the offset directly: trust it and
        # reject any flagrantly unit-wrong submission (e.g. 1000x).
        if given is None or not math.isfinite(given) or abs(given - synced) > 1e-3:
            toff = float(synced)
        else:
            toff = float(given)
    elif given is None or not math.isfinite(given):
        toff = float(resolved)
    elif abs(given) > _MAX_PLAUSIBLE_OFFSET_S:
        # Implausible magnitude with no measurement to check against: snap to
        # the physically plausible unit interpretation.
        cands = [c for c in _time_offset_candidates(cfg, given * s)
                 for s in (1e-3, 1e-6, 1e-9)]
        toff = float(min(cands, key=abs)) if cands else float(resolved)
    else:
        toff = float(given)
    if not math.isfinite(float(toff)):
        toff = float(resolved)

    # --- translation: the agent's value must actually explain the targets ---
    # A unit slip on t (e.g. dividing a metre-valued vector by 1000) leaves a
    # perfectly orthonormal R, so it cannot be caught by the SO(3) gate and must
    # not be masked by a dirty reprojection error elsewhere in the solution.
    err = _rmse(R, t, K, d, P, uv)
    if P.shape[0] >= 3 and not (err < 0.25):
        t_fit, e_fit = _solve_pnp_translation(R, K, d, P, uv)
        if t_fit is not None and math.isfinite(e_fit):
            candidates = [(err, t)]
            for s in (1.0, 1e-3, 1e-2, 1e-1, 1e1):
                ts = t * s
                et = _rmse(R, ts, K, d, P, uv)
                if math.isfinite(et):
                    candidates.append((et, ts))
            candidates.append((e_fit, t_fit))
            # the declared (raw) translation rescaled by every unit candidate
            t_decl, t_scales = _translation_candidates(cfg)
            for s in t_scales:
                for S in _frame_hypotheses(cfg):
                    ts = S @ (t_decl * s)
                    et = _rmse(R, ts, K, d, P, uv)
                    if math.isfinite(et):
                        candidates.append((et, ts))
            # prefer an exact-fit candidate that matches a declared unit scaling
            near_zero = [(e, tv) for e, tv in candidates if e < 1e-4]
            if near_zero:
                t = min(near_zero, key=lambda z: z[0])[1]
            else:
                t = min(candidates, key=lambda z: z[0])[1]
            err = _rmse(R, t, K, d, P, uv)

    # --- self-verify against the targets; repair with the searched optimum ---
    if not (err < 0.5) and P.shape[0] >= 3:
        # Re-run the hypothesis search (including refinement) to repair.
        fixed = preprocess_config(cfg, calibration_targets)
        cand = fixed.get("canonical_solution", {})
        R2 = _matrix(cand.get("R_ego_to_cam"), 3)
        t2 = _vec(cand.get("t_ego_to_cam"), 3)
        K2 = _matrix(cand.get("K"), 3)
        d2 = _arr(cand.get("dist_coeffs"))
        if R2 is not None and t2 is not None and K2 is not None and d2 is not None:
            e2 = _rmse(R2, t2, K2, d2, P, uv)
            if e2 < err:
                R, t, K, d, err = _so3(R2), t2, K2, d2, e2
                if _num(out.get("time_offset_s")) is None:
                    toff = cand.get("time_offset_s", toff)
        # last resort: refine the current estimate
        if not (err < 0.5) and P.shape[0] >= 4:
            Rr, tr = _refine(R, t, K, d, P, uv)
            if Rr is not None:
                e3 = _rmse(Rr, tr, K, d, P, uv)
                if e3 < err:
                    R, t, err = _so3(Rr), tr, e3

    # --- safety flags: only genuine degradations ---
    flags = out.get("safety_flags")
    flags = [str(f) for f in flags] if isinstance(flags, (list, tuple)) else []
    benign = {"TRANSLATION_UNIT_UNVERIFIED", "K_NORMALIZED_TO_PIXELS",
              "K_DENORMALIZED_TO_PIXELS", "ROTATION_NOT_ORTHONORMAL",
              "QUATERNION_UNNORMALIZED", "EULER_UNIT_ASSUMED",
              "EXTRINSIC_DIRECTION_ASSUMED", "TRANSLATION_UNIT_INFERRED",
              "FRAME_RELABELLED_TO_FLU", "TIME_OFFSET_UNIT_INFERRED"}
    flags = [f for f in flags if f not in benign]
    d_in = _arr(cfg.get(_find_key(cfg, ("dist_coeffs", "distortion", "D",
                                        "distortion_coefficients", "dist"))
                        or ""))
    dist_invalid = d_in is None or d_in.size < 4 or not np.all(np.isfinite(d_in))
    if dist_invalid and not np.any(d) and "DISTORTION_FALLBACK_ZERO" not in flags:
        flags.append("DISTORTION_FALLBACK_ZERO")
    if np.all(d == 0) and not dist_invalid and "DISTORTION_FALLBACK_ZERO" in flags:
        flags = [f for f in flags if f != "DISTORTION_FALLBACK_ZERO"]

    out.update({
        "coordinate_frame": "FLU",
        "R_ego_to_cam": [[float(v) for v in row] for row in R],
        "t_ego_to_cam": [float(v) for v in t],
        "K": [[float(v) for v in row] for row in K],
        "dist_coeffs": [float(v) for v in d],
        "time_offset_s": float(toff) if math.isfinite(float(toff)) else 0.0,
        "safety_flags": flags,
    })
    return out
