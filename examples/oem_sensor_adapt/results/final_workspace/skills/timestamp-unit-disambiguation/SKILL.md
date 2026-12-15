---
name: timestamp-unit-disambiguation
description: Resolve camera-LiDAR timestamp offset units (s / ms / us / ns) from sync samples and key suffixes, avoiding 1000x time_offset_s errors.
---

# Timestamp unit disambiguation

`time_offset_s` must be **camera_ts minus lidar_ts, expressed in seconds**.
Timestamp payloads arrive in different units per OEM (epoch ns/us, or plain
seconds), so the raw number is never self-describing — the *evidence* decides.

## Resolution order

1. **Timestamp sample pairs win.** If the config carries a list of sync samples
   (e.g. `sync_samples`, `time_sync`, `stamps`) each holding a camera and a
   LiDAR timestamp, then for each sample compute

   ```
   dt_i = camera_ts_i * scale(camera_key) - lidar_ts_i * scale(lidar_key)
   offset = median(dt_i)
   ```

   This is a *direct measurement*: it agrees across samples and is immune to
   scalar-field unit ambiguity. Never let a lone scalar override it.

2. **Per-key suffix scaling.** Scale each timestamp field by its own name:
   `*_us`/`*_usec` → 1e-6, `*_ms`/`*_msec` → 1e-3, `*_ns`/`*_nsec` → 1e-9,
   plain / `*_s` → 1.0. Match micro before milli so `us` never reads as `s`.

3. **No suffix?** Use the decade of the absolute epoch stamps:
   ~1e18 → ns, ~1e15 → us, ~1e12 → ms. (Absolute epochs are unambiguous —
   `1.71e15` is microseconds since epoch, not 54 million years.)

4. **Scalar-only configs.** A field like `time_offset_raw: 37500.0` is a
   *hint*, not a fact. Choose the factor from `{1, 1e-3, 1e-6, 1e-9}` that puts
   the result inside a physically plausible window of **±5 s**. Prefer the
   largest-magnitude factor that fits (i.e. treat a bare number as the finest
   unit consistent with plausibility).

## Sanity checks before answering

- `|time_offset_s| <= 5.0` for any real camera-LiDAR rig. Reject larger values
  immediately — they are always a unit error, typically 1000x.
- Sub-millisecond offsets are normal; a magnitude of tens of seconds is not.
  A value near a few tens (e.g. `37500`) is **milliseconds or microseconds**,
  so `0.0375 s` or `37.5 ms` — never `37.5 s`.
- Cross-check: `|scalar * scale - median(sync differential)| < 1 ms` when both
  are available. If they disagree, the differential is correct.
- Sign convention: positive means the camera clock is *ahead* of the LiDAR
  clock. If samples give a consistent negative value, report it negative.

## Red flags

- Reporting the raw scalar verbatim without any scaling decision.
- Deriving the unit from "value looks big" instead of from key suffixes, epoch
  decade, or agreement with measured differentials.
- Applying the same unit scale to both sides when only one key carries a
  suffix.
