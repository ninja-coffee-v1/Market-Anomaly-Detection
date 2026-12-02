# Study design

Written before any modelling or evaluation results existed, and committed to
git so the timestamp shows the targets, data split and success criteria were
fixed in advance. Any later change is recorded in the change log at the bottom,
with the reason for it.

## Question

Do unusual states of the order book (spikes in order-flow imbalance, liquidity
holes, bursts of cancellations) systematically come before short-horizon
volatility bursts or price moves?

## Data

- **Main dataset:** Coinbase limit order book data, 1-second snapshots with 15
  levels per side, 2021-04-07 11:32 to 2021-04-19 09:54 UTC. It's the Kaggle
  dataset `martinsn/high-frequency-crypto-limit-order-book-data`, recorded with
  `sadighian/crypto-rl`.
- **Coins:** BTC-USD first. ETH-USD and ADA-USD are added once the full pipeline
  works on BTC, as a cross-asset check.
- **Data quality** is checked by the scripts in `src/checks/`. Prices, clock and
  traded volume are validated against Coinbase's official 1-minute candles:
  prices to 0.0 bp (median), volume to within 0.3% after corrections.
  Recording artefacts are flagged in `src/ingest/load.py`, and flagged rows are
  excluded from training, evaluation and anomaly injection:
  - restart warm-ups (60 rows after each recorder restart);
  - stall duplicates: the recorder repeats its last snapshot for about 10 s,
    affecting 7.5% of BTC rows.
- **Known limits of the flow columns:** the per-level `market_notional` and
  `cancel_notional` columns miss most activity at levels that are emptied within
  the second. Trade flow therefore uses `buys`/`sells`, which match Coinbase,
  and OFI is computed from changes in book state (Cont, Kukanov & Stoikov 2014).

## Targets

An alert raised at second *t* is evaluated against what happens in the window
(*t*, *t* + *h*]:

| Target | Definition |
|---|---|
| **Volatility** | Realised volatility: the square root of the sum of squared 1-second log returns of the mid-price over the window. A **volatility burst** is a window in the top 1% of forward realised volatility, with the 1% threshold computed on the training period only. |
| **Direction** | The sign of the mid-price change over the window. Windows with no change are excluded from direction metrics. |

- **Horizon:** *h* = **30 s** is the main horizon. 10 s and 60 s are reported as
  robustness checks only. Conclusions are drawn from 30 s.

## No lookahead

- A feature at time *t* uses only rows at or before *t*.
- Labels use only rows after *t*.
- **Gaps and warm-ups:** a window never reaches across a recording gap or into
  a restart warm-up. A window that would do so is dropped.
- **Stall copies (`repeated` rows) are neutralised, not dropped.**
  - Inside a window, repeated rows keep the last real book state (carried
    forward), and their copied flows are set to zero.
  - Window totals therefore stay correct:
    - the catch-up row after a stall contains the stall's real trades (volume
      then matches Coinbase to within 0.3%);
    - the next real snapshot captures the book's net change over the stall.
  - What's lost is the detail of what happened *within* a stall.
- **Excluded rows (warm-up or repeated) are never scored or evaluated
  themselves.**
- Everything fitted to data is fitted on the training period only, then frozen:
  normalisation, thresholds (including the burst threshold) and model
  parameters.
- `tests/` will include automated checks for lookahead.

## Data split

The split is chronological. Nothing is shuffled.

| Set | Period (UTC) | Purpose |
|---|---|---|
| Train | 2021-04-07 11:32 – 04-13 23:59 | Fit models, normalisation and thresholds |
| Validation | 04-14 00:00 – 04-15 23:59 | Choose hyperparameters and alert thresholds |
| Test | 04-16 00:00 – 04-19 09:54 | **Used once**, for the final results |

The test period contains the 18 April crash, the biggest event in the dataset.
Models never see it during training, which matches real-world use. Test results
will be reported both with and without 18 April, so a single day can't drive
the conclusion.

## Evaluation

- **Alert budget.** Every model is set to the same average number of alerts:
  **10 per day on the validation period**. Models are compared at equal alert
  rates, not at thresholds each one chose for itself.
- **Synthetic anomalies.** Controlled anomalies are injected into clean
  stretches of the validation and test data, at known times and a range of
  strengths:
  - depth withdrawal;
  - trade bursts;
  - collapse of the best level's liquidity;
  - price discontinuities.

  Anomalies are injected into the **raw** order-book rows, and the features are
  recomputed by the normal feature code (`src/labels/inject.py`).

  - **Strengths** are set by how rare the anomaly is in the training data, each
    type compared with the natural quantity it most resembles:

    | Strength | Rarity |
    |---|---|
    | subtle | the natural 99th percentile |
    | **medium** | **the natural 99.9th percentile** (the level used in S1) |
    | strong | the natural 99.99th percentile (about as rare as the 10-per-day alert budget) |
    | extreme | twice the strong magnitude (for depth: the levels are emptied) |

    For depth types, the natural quantity is how thin the book is relative to
    its median over the previous 10 minutes. Raw depth changes can't be used,
    because BTC's book naturally loses 97%+ of its top-5 depth in 1% of 10 s
    windows.
  - **Where:** sites are drawn only from artefact-free stretches. They are
    **not** chosen by volatility, so anomalies land in calm and busy periods
    alike.
  - **How many:** 8 per day, at least 15 minutes apart, with types and
    strengths balanced. This is repeated over **10 independent replicates**
    (different sites each time, fixed seeds) so there are enough events to
    estimate recall per strength.
  - **When an anomaly counts as detected:** an alert within its window, or
    within 10 s after it.
  - **What counts as a false alarm:** any other alert.

  Reported: precision, recall and F1 at the alert budget, broken down by
  strength; and the false-alarm rate per day on uninjected data.
- **Natural events.**
  - *Lift:* the chance of a volatility burst after an alert, divided by the
    chance of a burst at any moment.
  - *Lead time:* how far ahead of each burst the alerts come (histogram).
  - *Direction:* the hit rate after alerts.
  - Confidence intervals use a **block bootstrap** with one-hour blocks. This
    resamples whole hours, so neighbouring seconds, which are correlated, stay
    together.
- **Baselines** that every model must beat:
  - random alerts at the same rate;
  - a naive "largest z-score" heuristic;
  - **recent volatility:** alert on the highest values of trailing 30 s realised
    volatility (`f_rv_30`), at the same alert budget. A detector has to add
    something beyond "volatility follows volatility".
- **Direction baseline:** the sign of best-level book imbalance
  (`f_imbalance_l0`) as a prediction of the next 30 s direction, evaluated at
  the same moments as the alerts. Any direction result from alerts is compared
  with this rule, not with 50%.
- **Speed:** p50 and p99 time to score one snapshot, measured in the replay
  loop on a single consumer PC.

### Evaluation rules (fixed in `src/evaluate/harness.py`)

These fill in details the sections above leave open. Every detector, baseline
included, is judged by this same code.

- **What one alert is.** An alert fires at the first second whose score
  reaches the threshold. No new alert can fire for the next **30 s** (the
  horizon), so each alert's window (*t*, *t* + 30] is a separate event, and
  "10 per day" means 10 events, not 10 seconds.
- **Threshold.** Set on the uninjected validation split to give
  10 × (validation rows / 86,400) alerts, then frozen for the test split and
  for injected data. When many rows share the same score at the cut-off, the
  threshold giving the count closest to the target is used (ties: fewer
  alerts), and the detector's actual alert rate is reported next to its
  results.
- **Lift.** P(burst in (*t*, *t* + 30] | alert at *t*) ÷ P(burst at any score
  point), within the same period, over seconds with a valid 30 s label. The
  95% interval comes from a block bootstrap over clock hours. Differences from
  each baseline use the same resampled hours (paired).
- **Lead time.** For each burst onset, the time since the most recent alert at
  most **300 s** before it. Reported as a histogram and as the share of onsets
  with an alert in the previous 30, 60 and 300 s.
- **Direction (exploratory).** Alerts carry no direction of their own. The
  imbalance-sign rule (and a trade-flow-sign rule) is scored at alert moments
  and at all moments. The question is whether direction is more predictable
  after an alert.
- **"Largest z-score" baseline.** For every feature, the mean and standard
  deviation are fitted on the training score points and frozen. The score is
  the largest |z| across all features.
- **F3 check.** For each artefact marker (within 2 minutes of a 4-hour mark,
  the row after a stall, the first 60 rows after a warm-up), the share of
  alerts on it is compared with its share among all scorable rows. It is
  flagged for investigation when alerts are at least 2× enriched on the marker
  and a one-sided binomial test gives p < 0.05.
- **Speed.** The time to rebuild the features from the last raw rows a
  detector needs, plus the time to score the newest row. Measured on 1,000
  random validation seconds.
- **Test split.** The runner refuses the test split unless asked explicitly
  (`--final`) and unless `src/` and `docs/` are committed. Every use is
  logged with the commit hash.

## Model ladder

Each step is reported, including steps that don't improve on the one before:

1. rolling z-score / MAD thresholds per feature;
2. Isolation Forest;
3. Bayesian online changepoint detection;
4. a small autoencoder or VAE over sliding windows.

## Success criteria (fixed in advance)

| | Criterion |
|---|---|
| S1 | At the alert budget, recall of at least **50% on medium-strength injected anomalies**, getting worse gradually (not suddenly) as strength decreases. |
| S2 | Volatility lift of at least **2**, with a 95% confidence interval that excludes 1, on the test period. It must also hold with 18 April excluded. |
| S3 | All three alert baselines are beaten (random, largest z-score, recent volatility), by a margin outside their confidence intervals. |
| S4 | p99 scoring time under **100 ms** per snapshot. |
| S5 | The deep model counts as worthwhile only if it beats the best simple model on S1 and S2 by a margin outside the confidence intervals. |

**Direction is exploratory.** We expect no reliable direction signal: anomalies
aren't obviously directional, and short-horizon direction is close to a coin
toss. A hit rate significantly above the imbalance baseline would be reported
as a finding, but isn't a success criterion. (Above 50% is not enough: in the
training data, imbalance alone predicts direction 60% of the time.)

## Failure and null results (reported whatever happens)

| | Outcome | How it will be reported |
|---|---|---|
| F1 | No model's lift confidence interval excludes 1 | "Unusual book states do not precede 30 s volatility bursts in this data" |
| F2 | The effect only appears on 18 April | The effect depends on market conditions, not a general property |
| F3 | Alerts cluster on recording-artefact markers: within 2 minutes of a 4-hour mark, the row after a stall, or the end of a warm-up | Treated as an artefact leaking into the model; investigated before anything else is concluded |
| F4 | The deep model doesn't beat the simple ones | Stated plainly |

## Known limitations, stated in advance

- **Twelve days, one exchange, one market regime** (near the April 2021 market
  peak). The second-exchange or second-period check is planned for later.
- **Incomplete per-level flow columns**, described under "Data".
- **No ground truth for anomalies.** Synthetic injections measure detection
  ability. Natural bursts measure usefulness. Neither is a true label.

## Change log

| Date | Change | Reason |
|---|---|---|
| 2026-11-24 | First version | — |
| 2026-11-24 | Stall copies inside a window are neutralised instead of the whole window being dropped. Made before any features or results existed. | Recorder stalls start every 129 rows (median), so the original rule kept only 49% of BTC rows with 30 s features and 30 s labels (29% with 60 s features). Stalls are also more frequent in busy minutes (66% of the busiest fifth contain one, against 40% of the quietest), so the original rule would have removed volatile periods preferentially and biased the main target. |
| 2026-11-25 | Added a "recent volatility" alert baseline (S3 now requires beating all three) and an imbalance-only direction baseline. Made after exploring the training split only, before any detector was built or any validation/test data was evaluated. | Exploration of the training split showed volatility is strongly persistent (rank correlation 0.42 between past and next 30 s realised volatility), so a detector that only flags recent volatility could have met S2 and the original S3 without detecting anything unusual. Book imbalance alone predicts the next 30 s direction 60% of the time, so 50% was the wrong reference. |
| 2026-11-25 | Defined the synthetic-injection protocol: strength levels (medium = natural 99.9th percentile), site selection, rate, 10 replicates, and the rule for counting a detection. This fills in detail the first version left open; it doesn't change any criterion. Made before any detector was built. | S1 refers to "medium-strength" anomalies, so what "medium" means had to be fixed before any detector was evaluated. |
| 2026-11-26 | Fixed the evaluation rules the first version left open: what counts as one alert (30 s refractory), how ties at the threshold are handled, the exact lift and lead-time definitions (300 s limit), direction as a conditional test, the "largest z-score" baseline definition, the F3 flag rule, and how speed is measured. Made after running only the three baselines on validation, before any detector was built; the test split is untouched. | These choices change every model's numbers, so they had to be fixed before any detector is compared. The tie rule came from running the baselines: the "largest z-score" baseline's top scores include ~250 exactly tied rows (an empty best level is a rare 0/1 feature), so its alert count can't be set to exactly 20; it is reported at its actual rate (6 per day) rather than tie-broken. |
| 2026-12-01 | Price discontinuities are injected as a shift of the mid-price and every level price by the **same whole number of ticks** (the nearest to the calibrated log return), keeping each level's coin quantity. Previously all prices were multiplied by e^(±jump). The calibrated strengths, sites and injection plans are unchanged. Made after rungs 1–3 had been evaluated on validation (rung 3's synthetic evaluation unfinished); the test split is untouched. Every rung's synthetic evaluation is re-run under the new rule. | Multiplying left prices off the $0.01 tick grid, so the tick-rounded features (effective spread in ticks, order-flow imbalance) changed for the rest of the recording segment, up to days after the jump. Alerts there counted as false alarms for every detector. A real price move keeps prices on the grid. Found while diagnosing a slow evaluation, not from any detector's results. |
| 2026-12-01 | For depth withdrawals and liquidity collapses, the depth left at each injected level is rounded to the cent, as the recorder stores notionals, so a removal that would leave less than half a cent empties the level. Calibrated strengths, sites and plans are unchanged; on validation this affects only the "extreme" strength and the ×2 and ×4 sweep factors, never medium, so S1 cannot change. Made after all four rungs had been evaluated on validation, and after seeing that no rung detects liquidity collapse at any strength; the test split is untouched. Every rung's synthetic evaluation is re-run. | The injection left dust amounts (for example $0.00001) at levels it meant to empty, a state the data cannot represent (the smallest resting level in the training data is $0.01). The level then still counted as occupied, so the spread never widened, unlike in a real collapse. |
