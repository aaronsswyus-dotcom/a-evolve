---
name: extrinsic-frame-and-unit-search
description: Resolve extrinsic direction (R vs R^T), body-frame relabelling (FLU/FRD/RDF), optical-axis sign and translation units (mm/cm/m) by joint reprojection-RMSE search - never by magnitude priors alone.
---

# Extrinsic direction, frame and unit disambiguation

The declared `extrinsic_R` / `extrinsic_t` may be expressed as

* **cam <- ego** or **ego <- cam** (direction), i.e. either `R` or `R^T`;
* in a **camera-like body frame** (FRD: x-fwd, y-right, z-down; RDF: x-right,
  y-down, z-fwd) instead of the canonical vehicle FLU frame;
* with the **optical axis sign flipped** (OpenCV looks down +Z, some vendors
  emit -Z);
* in **millimetres / centimetres** while metres are required.

These are *exact* relabellings, not noise. For a body-frame signed permutation
`S` mapping FLU -> source frame:

```
p_src = S @ p_FLU            =>   R_FLU = R_src @ S^T ,   t_FLU = S @ t_src
```

## Search, do not guess

Build the joint hypothesis set and score every element by OpenCV `plumb_bob`
reprojection RMSE against the 3D->2D targets:

```
R candidates:  R, R^T,  (R or R^T) @ S^T  for each frame S in {I, FRD, RDF, ...}
               times the optical-axis sign  diag(1, 1, -1)
t candidates:  S @ (t_raw * s),  s in {1, 1e-3, 1e-2, 1, 1e1}
```

Report the hypothesis with the smallest RMSE. A correct hypothesis lands at
**RMSE < 0.5 px**; a wrong one is typically 10-200 px away, so the choice is
unambiguous. Magnitude priors (`|t| in 0.05-60 m` => "must be metres") are
*only* used to order the search, never to eliminate candidates: a rig
translation exported in centimetres is perfectly normal.

## Rotation and translation are coupled

Transposing a rotation changes the translation implied by the same rigid
motion, and a few degrees of rotation error can be partly absorbed by a
translation shift. So:

1. never fix `R` from metadata and solve `t` alone;
2. after the discrete search, run a **full 6-DoF damped Gauss-Newton** on
   `(rotvec, t)` and keep the converged pose if its RMSE drops;
3. treat an RMSE ~ 0 pose as the physical answer, including its translation.

## Verify before answering

- `||R^T R - I||_F < 1e-5`, `det(R) = +1` (project with an SVD onto SO(3)).
- Project all targets: `p_cam = R @ p_ego + t`, then plumb bob
  `x_d = x(1 + k1 r^2 + k2 r^4 + k3 r^6) + 2 p1 x y + p2 (r^2 + 2x^2)`, etc.
- Require **RMSE < 0.5 px** and no target behind the camera (`Z > 0`).
- Sanity-check the recovered translation: it must be a rigid-rig offset, i.e.
  a few metres from the ego origin, with `|t|` consistent with the actual
  camera mounting height and longitudinal offset.
