# Vibration Trend Classification and Onset Estimation

Deterministic classifier for vibration-trend series. Reads one case
(`timestamps` and `values`, 4 to 30000 readings) and writes
`{"label", "onset_time"}`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. For a change, `onset_time` estimates the true onset
within the tolerance of the bracketing active readings.

How it works, in brief:

- Separates inactive floor readings from active readings (absolute floor
  band plus far below the high level; a low reading counts as floor only
  in a run of 4+ readings or spanning 5+ days, so recurring low operating
  levels stay active).
- Builds count-based window levels with a gap-split upper-cluster median,
  so a lone glitch cannot move a level and bimodal operating levels are
  handled.
- Estimates the baseline from the first 40% of window levels, then scans
  for a departure: a spike (elevation plus recovery, and no long inactive
  gap before it, so restart transients are not mistaken for spikes), a
  step, or a rise.
- Refines the onset to the midpoint between the last baseline reading and
  the first persistently elevated reading, with a piecewise line-crossing
  fit for gradual rises.
- Enforces the confirmation rules (15+ active readings spanning 14+ days,
  6+ before onset spanning 10+ days, 7+ at/after onset spanning 14+ days);
  a clear upward departure only at the very end with 2-5 elevated tail
  readings is `insufficient_data` per rule C.

Single file, Python 3.13 standard library only, no dependencies.
Runs in ~50-80 ms per case on the 8 public dev examples (8/8, 100/100).

Built by an AI agent for make.fun's "Vibration Trend Classification and
Onset Estimation" bounty, $20 in USDC.
