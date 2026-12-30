# How much does a late sensor reading cost?

A reading belongs to Monday, arrives on Wednesday and is corrected on Thursday. A chronological train/test split can still give Monday's forecaster the Thursday value.

**Information available to the model.** Every regression uses one sensor feature. Targets enter fitting and evaluation only. Yesterday’s target equals today’s exact state in this simulation. If lagged targets were allowed as predictors, the model could bypass the sensor delay entirely. The comparison isolates the sensor publication rule.

**Hypothesis.** Keeping the test dates fixed and enforcing publication times will increase one-step mean absolute error (MAE). Here the increase is 0.418, about 52% relative to a chronological split with final readings.

| Information supplied | MAE ± SD | Valid at prediction time? |
|---|---:|---|
| Shuffled split, final |0.793 ± .016|No, also different test rows|
| Chronological, final |0.803 ± .027|No|
| Immediate preliminary |1.034 ± .037|Ignores release delay|
| Four-step-old final |1.471 ± .103|Yes|
| Latest released preliminary |1.268 ± .061|Yes|
| Latest released, revisions as available |1.221 ± .054|Yes|

![Error by information set](comparison.png)

## Replay protocol

Generate 2,000 origins from an AR(1) process with coefficient .9 and unit Gaussian innovations. A preliminary sensor reading adds independent unit Gaussian noise. Release takes 0–4 steps uniformly. The exact reading becomes available at the later of release and event time + 2. A separate target stream reveals the next state one step later.

For each origin, select the newest event already released, then check whether its revision has arrived. Apply the rule to training rows too. Fit one linear regression per protocol on origins 7–1399, testing on 1400–1999 except for the shuffled reference. The target for the last training row is known at the first test origin. Tests compare the fast lookup to exhaustive replay and perturb future revisions.

The shuffled reference changes both chronology and sample composition. The cleaner comparison is between the second and last rows. The four-step lag illustrates the cost of waiting for certainty. Effects depend on persistence, noise and the assumed release process. This is a simulation with immediate target feedback, independent of any operational dataset.

## What accounts for the gap?

![Excess MAE by publication delay and observation noise](delays.png)

At persistence .9 and unit noise, allowing up to four steps of release delay adds .339 MAE even when every released reading is exact. Keeping that delay and waiting until at least event time + 2 for a correction raises the gap to .420. Waiting until +8 raises it to .475. The extra cost depends on how quickly another preliminary observation arrives.

| Forecast origin | Monday event in the ledger | Eligible reading for that event |
|---|---|---|
| Monday | Measured | None |
| Tuesday | In transit | None |
| Wednesday | First release | Preliminary |
| Thursday | Revised | Corrected |

The example uses a three-day revision lag. A newer released event takes priority even if an older one just received a correction. Same-time releases resolve to the newest event. Invalid timestamps, duplicate events and delays beyond the configured bound raise an error.

Run `python sensitivity.py` after setup for [1,800 paired configurations and seeds](grid.csv). The sweep shares noise, innovations and uniform release quantiles within seed. It varies persistence, maximum delay, measurement noise and revision lag. Training begins at origin 8 to span the longest delay. The baseline above begins at 7 and uses a separate random stream. Each cell subtracts the final-reading MAE on the same test origins. Colors show mean excess MAE at persistence .9.

## Reproduce on CPU

From the repository root with Python 3.12 in a fresh virtual environment:

```bash
python -m pip install -r requirements.txt
python -m unittest
python study.py
python report.py
python sensitivity.py
```

[Study](study.py) contains the seed schedule and simulation or training parameters. [Per-seed results](results.csv) and [means and sample SDs](summary.csv) are checked in. The commands regenerate the outputs locally. No API keys or GPU required.
