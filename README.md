<<<<<<< HEAD
# Market Anomaly Detection

This project asks whether unusual states of a cryptocurrency limit order book
can warn of short bursts of volatility before they happen. It works with one
second order-book snapshots from Coinbase, builds a set of anomaly detectors of
increasing complexity, and judges every one of them against simple baselines
using rules that were fixed before any results existed.

The work is still in progress. Every result below comes from the validation
period. The test period has not been touched and will be used once, at the end.

## The question

Do unusual states of the order book, such as spikes in order-flow imbalance,
sudden holes in liquidity or bursts of cancellations, systematically come
before short-horizon volatility bursts or price moves?

An alert raised at second *t* is judged on what happens in the following 30
seconds. A volatility burst is a 30 second window whose realised volatility
(the square root of the sum of squared one-second log returns of the
mid-price) is in the top 1% of the training period. The direction of the price
move over the same window is also examined, but only as an exploratory
question, since short-horizon direction is close to a coin toss.

The full study design, including the targets, data split, evaluation rules and
success criteria, is in [docs/DESIGN.md](docs/DESIGN.md). It was committed
before any modelling began, so the git history shows the criteria were set in
advance. Every later change is recorded in its change log with the reason for
it and what had been seen at the time.

## The data

The main dataset is the Kaggle dataset
[`martinsn/high-frequency-crypto-limit-order-book-data`](https://www.kaggle.com/datasets/martinsn/high-frequency-crypto-limit-order-book-data),
recorded with `sadighian/crypto-rl`. It holds one-second snapshots of the
Coinbase order book, 15 price levels per side, from 7 to 19 April 2021, for
BTC-USD, ETH-USD and ADA-USD. BTC is used first; ETH and ADA will follow as a
cross-asset check once the BTC pipeline is complete.

Before any modelling, the data was checked against Coinbase's official
one-minute candles. Prices match to 0.0 basis points (median) and traded
volume to within 0.3% after corrections. The checks also found two recording
artefacts, which are flagged and excluded from training, evaluation and
anomaly injection:

- a warm-up of 60 rows after each restart of the recorder, where activity is
  still well above normal;
- stalls, where the recorder repeats its last snapshot for about 10 seconds,
  affecting 7.5% of BTC rows. These are neutralised rather than dropped, so
  that window totals stay correct (the reasoning is in the design document).

The per-level market and cancellation flow columns miss most activity at
levels that are emptied within the second, so trade flow is taken from the
`buys` and `sells` columns (which match Coinbase), and order-flow imbalance is
computed from changes in the book itself, following Cont, Kukanov and Stoikov
(2014).

The data is split by time, with nothing shuffled:

| Set | Period (UTC) | Purpose |
|---|---|---|
| Train | 7 April 11:32 to 13 April | Fit models, normalisation and thresholds |
| Validation | 14 to 15 April | Choose settings and alert thresholds |
| Test | 16 April to 19 April 09:54 | Used once, for the final results |

The test period contains the crash of 18 April, the largest event in the
dataset, so its results will also be reported without that day.

## How detectors are judged

Every detector is held to the same alert budget of 10 alerts per day on the
validation period, so they are compared at equal alert rates rather than at
thresholds each one chose for itself. Each is then judged in two ways.

- **Natural events.** The main measure is lift: the chance of a burst in the
  30 seconds after an alert, divided by the chance of a burst at any moment.
  Confidence intervals come from a block bootstrap over whole hours, so that
  neighbouring seconds, which are correlated, stay together.
- **Synthetic anomalies.** Four kinds of anomaly (depth withdrawal, trade
  bursts, collapse of the best level's liquidity and price jumps) are injected
  into the raw order-book rows at known times, and the features are
  recomputed from the altered rows by the normal feature code. Their strengths
  are set by how rare they would be naturally, with "medium" matching the
  natural 99.9th percentile. Recall is measured at each strength.

Three baselines must be beaten: random alerts at the same rate, the largest
z-score across all features, and simply alerting on high recent volatility.
The last of these matters because volatility is strongly persistent (the rank
correlation between past and next 30 second volatility is 0.42), so a detector
could look useful while only rediscovering that volatility follows volatility.

The detectors form a ladder, and each step is reported whether or not it
improves on the one before:

1. a rolling robust z-score per feature;
2. an Isolation Forest;
3. Bayesian online changepoint detection (BOCPD);
4. a small one-dimensional convolutional autoencoder over a sliding window.

## Headline results (validation period, BTC)

On validation, 2.13% of seconds are followed by a burst, so a lift of 10 means
an alert is followed by a burst about 21% of the time.

| Detector | Lift [95% CI] | Alerts followed by a burst | Medium recall (target 0.50) | p99 scoring time |
|---|---|---|---|---|
| Random alerts (baseline) | 4.7 [0.0, 13.2] | 2 of 20 | 0.05 | 13 ms |
| Largest z-score (baseline) | 19.6 [7.5, 37.6] | 5 of 12 | 0.00 | 13 ms |
| **Recent volatility (baseline)** | **37.6 [23.4, 75.6]** | **16 of 20** | 0.00 | 13 ms |
| Rolling robust z-score | 14.1 [3.4, 33.6] | 6 of 20 | **0.20** | 22 ms |
| Isolation Forest | 28.2 [17.9, 54.7] | 12 of 20 | 0.00 | 28 ms |
| BOCPD | 0.0 | 0 of 20 | 0.03 | 92 ms |
| Autoencoder | 23.5 [13.8, 52.1] | 10 of 20 | not yet run | not yet run |

The largest z-score baseline gives only 12 alerts rather than 20, because many
rows tie at its threshold, and it is reported at its actual rate. The
autoencoder row shows the variant chosen on validation lift after the latest
feature change; its full synthetic evaluation has not been run yet. Timings
were taken on a consumer PC with other work running and varied by up to two
times between runs, so they will be measured again on an idle machine before
the final test run.

What these results suggest so far:

- **No detector beats recent volatility.** Isolation Forest and the
  autoencoder do well against random alerts, but their lift is below that of
  simply flagging the most volatile recent moments. On validation, then, the
  anomaly detectors appear to add little beyond the persistence of volatility.
- **Synthetic anomalies at medium strength are largely missed.** The rolling
  z-score is the only detector to catch any (0.20 overall, mostly trade
  bursts, of which it catches 80%). The autoencoder detects depth withdrawals
  only once the top levels of the book are almost completely emptied, and no
  detector reliably catches a collapse of the best level at any strength.
- **BOCPD finds a different kind of change.** It fires on shifts in regime
  during calm periods, which are not followed by bursts, and a five to ten
  second injection is too short to look like a new regime.
- **The deep model does not beat the simple ones**, which the design commits
  to stating plainly.
- **No detector's alerts cluster on recording artefacts**, apart from the
  largest z-score baseline, which is enriched on the row after a stall.

Against the pre-registered success criteria, on validation: S1 (medium recall
of at least 50%) is not met by any detector; S3 (beating all three baselines)
is not met; S4 (p99 scoring time under 100 ms) is met by every detector,
though BOCPD's margin is narrow; and S5 (the deep model beating the best
simple one) is not met. S2 (a lift of at least 2 whose interval excludes 1)
is judged on the test period only.

The figures for lift, recall against strength and lead time can be drawn with
`python -m src.analysis.eval_figures --symbol BTC`, which writes light and dark
versions to `reports/figures/`.

## Things to bear in mind

- **The market changes between the periods.** Bursts are defined relative to
  the training period, where they occur 1% of the time by definition. They
  occur 2.13% of the time on validation and 6.44% on test, as the market
  became far more volatile after Coinbase's stock-market listing on 14 April
  and through the crash. Lift uses each period's own base rate, so it remains
  comparable, but detectors calibrated on calm data will face a much busier
  market on test.
- **Medium-strength anomalies are not that rare.** Medium is defined as the
  natural 99.9th percentile, which is about 86 seconds per day, while the
  alert budget is 10 alerts per day. A detector that looks at one quantity
  alone therefore cannot flag every medium-strength injection without also
  flagging many natural moments that are just as extreme. This makes S1 hard
  to meet by construction, and it should be read with that in mind.
- **The injected anomalies are stylised.** They measure whether a detector can
  see a given kind of change, not whether real anomalies look like this.
  Neither the injections nor the natural bursts are a true label for what an
  anomaly is.
- **BTC's best level empties naturally quite often.** The book is sparse, so
  an emptied best level, or a very wide effective spread, looks like an
  ordinary thin moment. This appears to be why liquidity collapses are missed.
- **Twelve days, one exchange and one market regime**, close to the market
  peak of April 2021. A second exchange or period is planned for later.

## Current progress

Done:

- Data download, conversion to Parquet, and quality checks against the book
  itself and against Coinbase's official candles.
- The study design, committed before modelling.
- A BTC feature library (33 features, 25 of which feed the ladder's models),
  natural burst labels and the synthetic injection protocol.
- The evaluation harness, with tests that check for lookahead in every
  detector.
- All four steps of the ladder, built and evaluated on BTC validation, plus
  evaluation figures.
- Two fixes to the injection and features after the first round of results,
  each recorded in the design's change log: depth left at an injected level is
  rounded to the cent, as the recorder stores it, and the depth-change
  features use a one-cent floor so that an emptied side gives a large but
  finite value. A best-level depth-change feature was added at the same time.

In progress:

- Re-choosing the autoencoder after the feature change. The chosen variant
  scored 23.5 with its first seed, but 16.5 with each of two further seeds, so
  its lift on validation is probably nearer 16 to 20. Its full synthetic
  evaluation is next.

Still to do:

- Measure scoring time on an idle machine.
- Run the final evaluation on the test period, once, with and without
  18 April.
- Repeat the pipeline on ETH and ADA as a cross-asset check.

## Repository layout

| Path | Contents |
|---|---|
| `data/` | Download scripts for the Kaggle order-book data and Coinbase's candles |
| `src/ingest/` | Conversion to Parquet and loading, including the artefact flags |
| `src/checks/` | Data-quality checks |
| `src/features/` | The feature library |
| `src/labels/` | Natural burst labels and synthetic anomaly injection |
| `src/evaluate/` | The evaluation harness, the detectors and the runner |
| `src/analysis/` | Exploratory statistics and evaluation figures |
| `tests/` | Tests, including the lookahead checks |
| `docs/DESIGN.md` | The pre-registered study design and its change log |

## Reproducing the results

The project uses Python with pinned dependencies. PyTorch is installed
separately, as a CPU-only build, for the autoencoder.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

Downloading the data needs a Kaggle API token. The raw data is about 5.5 GB
and is never committed; the download script records the size and SHA-256 hash
of every file, so it is clear which version of the dataset the results came
from.

```
python data/download_kaggle.py
python data/download_coinbase_candles.py
python src/ingest/to_parquet.py
python -m src.features.build --symbol BTC
python -m src.labels.natural --symbol BTC
python -m src.labels.inject --symbol BTC --replicates 10 --factors 0.25 0.5 1 2 4
python -m src.evaluate.run --symbol BTC --factors --workers 4 --detectors random max_abs_z recent_vol robust_z_60m iforest_t300_s256 bocpd_h30m ae_w120_b8
python -m pytest
```

Without `--detectors`, the runner evaluates the three baselines only.

The data checks in `src/checks/` can be run in the same way, for example
`python -m src.checks.book_validity`. The evaluation runner refuses the test
period unless it is asked for explicitly with `--split test --final` and the
code and design are committed, and every use of it is logged with the commit
hash.
=======
# Market-Anomaly-Detection
Project write up to be added on completion, for current aims please see docs\DESIGN.md
>>>>>>> c4cc81b4d3b5e98819d2b4ee0408f0c5b6e557dd
