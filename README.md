# Vibration Trend Classification and Onset Estimation — make.fun entry

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/hong1231239/makefun-vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/hong1231239/makefun-vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A Python 3.13 (stdlib only) classifier that reads one vibration series and
infers its trend label plus the onset time of the change.

## How it works

`main.py` reads a UTF-8 JSON line from `$MAKEFUN_INPUT_DIR/<id>.in`
(`timestamps` + `values`, 4–30000 elements) and writes one JSON line to
`$MAKEFUN_OUTPUT_DIR/<id>.out` with `label` and `onset_time`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data` (rules A/B/C from the brief, implemented as written).

Everything runs in the log10 domain: floor/inactive detection, a
both-sides glitch filter, bimodal-gap baseline levels, spike detection
(elevation + observed recovery), rise-vs-step discrimination, and onset as
the first reading clearing baseline + max(0.06, 1.5σ), confirmed by the
median of the next 7 days.

## Results

- **8/8 dev examples pass** with the kit checker (dev-1..dev-8).
- Deterministic: two runs write byte-identical output.
- A synthetic 30,000-element series runs in ~330 ms (cap 1.2 s).

## Files

- `main.py` — the classifier (13,733 B, stdlib only)
- `LICENSE` — MIT

Built with Muse. Referral: [m1cjq5ww](https://make.fun/r/m1cjq5ww)
