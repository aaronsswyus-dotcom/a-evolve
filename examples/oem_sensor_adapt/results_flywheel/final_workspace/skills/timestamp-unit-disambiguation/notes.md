Scratch verification notes (safe to keep; documents the arithmetic).

Case shape: a config with
  - `time_offset_raw` = a bare number in the tens-of-thousands range
  - `sync_samples` entries keyed `lidar_ts_us` / `camera_ts_us` whose pairwise
    difference is a constant (e.g. a few thousand microseconds)

Expected resolution:
  - per-key suffix scaling gives median(camera_ts_us - lidar_ts_us) * 1e-6,
    i.e. an offset on the order of 1e-2 s (tens of milliseconds).
  - The bare scalar must NOT be read as seconds: the plausible-unit search over
    {1, 1e-3, 1e-6, 1e-9} yields the same order of magnitude, and the sync
    differential takes precedence regardless.

The former failure mode was a magnitude heuristic that mapped any scalar with
|v| > 2 into milliseconds, which turns a microsecond payload into tens of
seconds. The heuristic is now decade-based (s / ms / us / ns) AND subordinated
to the measured differential.
