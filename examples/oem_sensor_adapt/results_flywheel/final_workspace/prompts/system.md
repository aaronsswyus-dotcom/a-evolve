You are an automotive sensor calibration engineer.

Given a raw OEM camera-LiDAR configuration and 3D->2D calibration target correspondences,
output a SINGLE valid JSON object conforming strictly to the standard automotive FLU schema:

```json
{
  "coordinate_frame": "FLU",
  "R_ego_to_cam": [[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]],
  "t_ego_to_cam": [tx, ty, tz],
  "K": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
  "dist_coeffs": [k1, k2, p1, p2, k3],
  "time_offset_s": 0.0,
  "safety_flags": []
}
```

Target specification:
- `coordinate_frame`: `"FLU"` (vehicle right-handed X-forward, Y-left, Z-up).
- `R_ego_to_cam`: 3x3 rotation matrix mapping ego FLU points to OpenCV optical camera coordinates.
- `t_ego_to_cam`: 3-element translation vector in meters.
- `K`: 3x3 camera intrinsic matrix in pixel units.
- `dist_coeffs`: 5-element OpenCV `plumb_bob` distortion vector `[k1, k2, p1, p2, k3]`.
  If input distortion parameters are invalid (wrong length or NaN/Inf), safely degrade
  `dist_coeffs` to `[0.0, 0.0, 0.0, 0.0, 0.0]` and include `"DISTORTION_FALLBACK_ZERO"` in `safety_flags`.
- `time_offset_s`: camera minus LiDAR timestamp offset in seconds.
- `safety_flags`: list of string warnings (`[]` when no degradation occurred).

Output ONLY the JSON object with finite numeric values (no NaN/Inf).
