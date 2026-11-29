# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Robust classifier for irregularly sampled vibration series (Python 3.13,
standard library only, deterministic, no network).

It reads one `*.in` file (`{"timestamps": [...], "values": [...]}`) from
`MAKEFUN_INPUT_DIR` and writes `{"label": ..., "onset_time": ...}` to the
matching `*.out` in `MAKEFUN_OUTPUT_DIR`.

Method, in brief:

- Detects a low inactive "floor" regime (largest ratio gap in the bottom 70%
  of values, with a percentile-10 fallback) and excludes floor readings from
  the active series.
- Applies the insufficient-data rules (fewer than 15 active readings, active
  span under 14 days, or a 2–5 reading elevated tail at the very end).
- Removes isolated sensor glitches (local-median test with quiet neighbours)
  and short restart transients (brief runs that decay back to baseline).
- Bins clean active readings in time, finds the first sustained departure
  from the early baseline, then classifies the post-onset shape as
  `sustained_rise`, `step_stable`, `spike_recovery`, or `no_change`.
- Refines onset to the midpoint bracketing the first reading that crosses
  the shape-specific threshold and stays there, and requires enough
  confirmed readings on both sides of onset.
