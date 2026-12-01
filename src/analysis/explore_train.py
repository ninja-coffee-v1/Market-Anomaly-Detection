"""Exploratory statistics on the training split only (docs/DESIGN.md).

Usage, from the repo root, after `python -m src.features.build --symbol BTC`:
    python -m src.analysis.explore_train --symbol BTC

This prints a summary and writes figures to reports/figures/. The sections are:

  1. Returns, covering the fat tails and how often the price does not move.
  2. A replication of Cont, Kukanov & Stoikov (2014). Over non-overlapping 10 s
     intervals, the mid-price change (in ticks) is regressed on OFI (in coins),
     with one regression per 30-minute window. Their result was a high R^2 and
     a slope inversely proportional to depth (beta ~ c / depth^lambda, with
     lambda ~ 1). This is contemporaneous, so it checks that the features are
     right rather than making a prediction.
  3. Volatility persistence, as the autocorrelation of 30 s realised
     volatility. This is the baseline that any anomaly signal has to beat.
  4. The time-of-day pattern in volatility, and the minutes after 4-hour marks.
  5. Which features carry information about forward 30 s volatility beyond
     recent volatility, measured as the partial rank correlation controlling
     for f_rv_30 and f_rv_60, with 1-hour block-bootstrap 95% intervals.
  6. Direction, asking whether OFI or trade imbalance predicts the next 30 s
     return.
  7. A preview of the volatility-burst threshold (the top 1% of y_rv_fwd_30).
"""

import argparse
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt 

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data" / "processed" / "features"
FIG_DIR = ROOT / "reports" / "figures"
TICK = {"BTC": 0.01, "ETH": 0.01, "ADA": 0.0001}
N_BOOT = 300
RNG = np.random.default_rng(0)

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES_1, SERIES_2 = "#2a78d6", "#eb6834"

def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)
    print(f"  [figure] reports/figures/{name}")


def load_train(symbol: str) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    df = con.execute(
        f"SELECT * FROM '{(FEATURES / f'{symbol}.parquet').as_posix()}' WHERE split = 'train' ORDER BY src_row"
    ).df()
    df["system_time"] = df["system_time"].dt.tz_convert("UTC")
    df["hour_block"] = df["system_time"].dt.floor("h")
    return df


def block_bootstrap(sample: pd.DataFrame, statistic, n_boot: int = N_BOOT) -> tuple[float, float]:
    """Return a 95% interval for `statistic(sample)`, resampling whole hours."""
    groups = [g for _, g in sample.groupby("hour_block")]
    reps = []
    for _ in range(n_boot):
        pick = RNG.integers(0, len(groups), len(groups))
        reps.append(statistic(pd.concat([groups[i] for i in pick])))
    return tuple(np.nanpercentile(reps, [2.5, 97.5]))


def partial_rank_corr(df: pd.DataFrame, x: str, y: str, controls: list[str]) -> float:
    """Return the Spearman correlation of x and y after regressing both, ranked,
    on the controls."""
    ranks = df[[x, y] + controls].rank().to_numpy()
    Z = np.column_stack([np.ones(len(ranks)), ranks[:, 2:]])
    resid = ranks[:, :2] - Z @ np.linalg.lstsq(Z, ranks[:, :2], rcond=None)[0]
    return float(np.corrcoef(resid[:, 0], resid[:, 1])[0, 1])


def returns_section(df: pd.DataFrame) -> None:
    r = df.loc[df["score_point"], "f_ret_1s"].dropna()
    print("\n1. One-second returns (score points)")
    print(f"  share of seconds with no mid-price change: {100 * (r == 0).mean():.1f}%")
    print(f"  excess kurtosis: {stats.kurtosis(r):.0f}   (normal distribution = 0)")
    print(f"  std {r.std():.2e}; 1st/99th pct {r.quantile(0.01):.2e} / {r.quantile(0.99):.2e}")


def cont_section(df: pd.DataFrame, symbol: str) -> None:
    tick = TICK[symbol]
    d = df[df["score_point"] & df["f_ofi_l0_10"].notna() & (df["src_row"] % 10 == 0)].copy()
    prev_mid = df.set_index("src_row")["mid"].reindex(d["src_row"] - 10).to_numpy()
    d["dp_ticks"] = (d["mid"].to_numpy() - prev_mid) / tick
    d["ofi_coins"] = d["f_ofi_l0_10"] / d["mid"]
    d["ofi5_coins"] = d["f_ofi_l5_10"] / d["mid"]
    d["depth_coins"] = d["f_depth_l0_usd"] / 2 / d["mid"]          # The average of the bid and ask sides.
    d["window"] = d["system_time"].dt.floor("30min")
    d = d.dropna(subset=["dp_ticks"])

    rows = []
    for w, g in d.groupby("window"):
        if len(g) < 100:
            continue
        fit = stats.linregress(g["ofi_coins"], g["dp_ticks"])
        fit5 = stats.linregress(g["ofi5_coins"], g["dp_ticks"])
        rows.append({"window": w, "n": len(g), "beta": fit.slope, "r2": fit.rvalue ** 2,
                     "r2_l5": fit5.rvalue ** 2, "p": fit.pvalue, "depth": g["depth_coins"].mean()})
    res = pd.DataFrame(rows)
    pos = res[res["beta"] > 0]
    lam = stats.linregress(np.log(pos["depth"]), np.log(pos["beta"]))

    print("\n2. Cont, Kukanov & Stoikov replication (10 s intervals, one regression per 30 min)")
    print(f"  windows: {len(res)}, intervals per window: median {res['n'].median():.0f}")
    print(f"  R^2 best-level OFI: median {res['r2'].median():.2f}, mean {res['r2'].mean():.2f} "
          f"(Cont et al.: ~0.65 on average for US equities)")
    print(f"  R^2 multi-level OFI (levels 1-5): median {res['r2_l5'].median():.2f}")
    print(f"  slope positive in {100 * (res['beta'] > 0).mean():.0f}% of windows; "
          f"significant (p<0.01) in {100 * (res['p'] < 0.01).mean():.0f}%")
    print(f"  slope vs depth: log(beta) = a - lambda*log(depth), lambda = {-lam.slope:.2f} "
          f"(R^2 {lam.rvalue ** 2:.2f}; Cont et al.: lambda ~ 1)")

    example = res.loc[(res["r2"] - res["r2"].median()).abs().idxmin(), "window"]
    g = d[d["window"] == example]
    fit = stats.linregress(g["ofi_coins"], g["dp_ticks"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.scatter(g["ofi_coins"], g["dp_ticks"], s=10, color=SERIES_1, alpha=0.6, linewidths=0)
    xs = np.linspace(g["ofi_coins"].min(), g["ofi_coins"].max(), 50)
    ax.plot(xs, fit.intercept + fit.slope * xs, color=INK, linewidth=1.5)
    style(ax, "Price change vs OFI, one typical 30-min window",
          f"OFI over 10 s ({symbol})", "Mid-price change over 10 s (ticks)")
    ax.annotate(f"{example:%d %b %H:%M} UTC\nR² = {fit.rvalue ** 2:.2f}, n = {len(g)}", (0.03, 0.95),
                xycoords="axes fraction", va="top", color=INK_2, fontsize=9)
    ax = axes[1]
    ax.hist(res["r2"], bins=30, color=SERIES_1, edgecolor=SURFACE, linewidth=1)
    ax.axvline(res["r2"].median(), color=INK, linewidth=1.5)
    ax.annotate(f"median {res['r2'].median():.2f}", (res["r2"].median(), ax.get_ylim()[1] * 0.92),
                xytext=(6, 0), textcoords="offset points", color=INK, fontsize=9)
    style(ax, f"R² across all {len(res)} windows", "R² of price change on OFI", "Windows")
    save(fig, f"{symbol}_cont_ofi.png")


def persistence_section(df: pd.DataFrame, symbol: str) -> None:
    sub = df[(df["src_row"] % 30 == 0) & df["score_point"]]
    blocks = sub.set_index(sub["src_row"] // 30)["y_rv_fwd_30"]
    log_rv = np.log(blocks.where(blocks > 0)).reindex(range(blocks.index.min(), blocks.index.max() + 1))
    lags = np.arange(1, 121)
    acf = [log_rv.corr(log_rv.shift(k)) for k in lags]

    s = df[(df["src_row"] % 30 == 0) & df["score_point"]].dropna(subset=["f_rv_30", "y_rv_fwd_30"])
    rho = stats.spearmanr(s["f_rv_30"], s["y_rv_fwd_30"]).statistic
    ci = block_bootstrap(s, lambda x: stats.spearmanr(x["f_rv_30"], x["y_rv_fwd_30"]).statistic)
    print("\n3. Volatility persistence (non-overlapping 30 s blocks)")
    print(f"  Spearman(past 30 s RV, next 30 s RV) = {rho:.2f}  [95% CI {ci[0]:.2f}, {ci[1]:.2f}]")
    print(f"  autocorrelation of log 30 s RV: lag 1 (30 s) {acf[0]:.2f}, lag 10 (5 min) {acf[9]:.2f}, "
          f"lag 120 (1 h) {acf[119]:.2f}")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(lags * 0.5, acf, color=SERIES_1, linewidth=2)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    style(ax, "Volatility clusters: autocorrelation of 30 s realised volatility (log)",
          "Lag (minutes)", "Autocorrelation")
    ax.set_ylim(min(0, min(acf)) - 0.05, 1)
    save(fig, f"{symbol}_rv_autocorrelation.png")


def seasonality_section(df: pd.DataFrame, symbol: str) -> None:
    s = df[df["score_point"]].dropna(subset=["y_rv_fwd_30"])
    by_hour = s.groupby(s["system_time"].dt.hour)["y_rv_fwd_30"].median()
    rel = by_hour / s["y_rv_fwd_30"].median()
    near = s["secs_since_4h"] < 600
    print("\n4. Time-of-day pattern (median forward 30 s RV, relative to the overall median)")
    print(f"  quietest hour {rel.idxmin():02d}:00 UTC ({rel.min():.2f}x), busiest {rel.idxmax():02d}:00 UTC "
          f"({rel.max():.2f}x)")
    print(f"  first 10 min after a 4-hour mark: "
          f"{s.loc[near, 'y_rv_fwd_30'].median() / s.loc[~near, 'y_rv_fwd_30'].median():.2f}x the rest "
          "(warm-up rows already excluded)")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(rel.index, rel.values, width=0.75, color=SERIES_1)
    ax.axhline(1, color=INK_2, linewidth=0.8)
    style(ax, "Volatility by hour of day (training days only, ~6.5 days: noisy)",
          "Hour (UTC)", "Median 30 s RV / overall median")
    ax.set_xticks(range(0, 24, 2))
    save(fig, f"{symbol}_rv_by_hour.png")


def feature_section(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    feats = [c for c in df.columns if c.startswith("f_") and c not in ("f_rv_30", "f_rv_60")]
    s = df[(df["src_row"] % 30 == 0) & df["score_point"]].dropna(subset=feats + ["f_rv_30", "f_rv_60", "y_rv_fwd_30"])
    controls = ["f_rv_30", "f_rv_60"]
    rows = []
    for f in feats:
        rows.append({
            "feature": f,
            "spearman": stats.spearmanr(s[f], s["y_rv_fwd_30"]).statistic,
            "partial": partial_rank_corr(s, f, "y_rv_fwd_30", controls),
            "ci": block_bootstrap(s, lambda x, f=f: partial_rank_corr(x, f, "y_rv_fwd_30", controls), 150),
        })
    res = pd.DataFrame(rows).sort_values("partial", key=np.abs, ascending=False)
    print(f"\n5. Features vs next 30 s volatility (n = {len(s):,} non-overlapping samples)")
    print("  partial = rank correlation after removing what recent volatility (f_rv_30, f_rv_60) explains")
    print(f"  {'feature':<24} {'spearman':>9} {'partial':>8}   95% CI (hour blocks)")
    for _, r in res.iterrows():
        flag = "" if r["ci"][0] > 0 or r["ci"][1] < 0 else "   (CI includes 0)"
        print(f"  {r['feature']:<24} {r['spearman']:>9.3f} {r['partial']:>8.3f}   [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]{flag}")

    top = res.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = np.arange(len(top))
    ax.barh(y, top["partial"], height=0.6, color=SERIES_1)
    lo = top["partial"] - np.array([c[0] for c in top["ci"]])
    hi = np.array([c[1] for c in top["ci"]]) - top["partial"]
    ax.errorbar(top["partial"], y, xerr=[lo, hi], fmt="none", ecolor=INK_2, elinewidth=1, capsize=2)
    ax.axvline(0, color=INK_2, linewidth=0.8)
    ax.set_yticks(y, top["feature"])
    style(ax, "Information about next 30 s volatility beyond recent volatility",
          "Partial rank correlation (controls: f_rv_30, f_rv_60), 95% CI", "")
    save(fig, f"{symbol}_feature_partial_corr.png")
    return res


def direction_section(df: pd.DataFrame) -> None:
    s = df[(df["src_row"] % 30 == 0) & df["score_point"]].dropna(subset=["y_ret_fwd_30"])
    s = s[s["y_ret_fwd_30"] != 0]
    print(f"\n6. Direction of the next 30 s (n = {len(s):,}, zero moves dropped)")
    for f in ("f_ofi_l0_30", "f_ofi_l5_30", "f_trade_imb_30", "f_imbalance_l0", "f_imbalance_l5"):
        x = s.dropna(subset=[f])
        rho = stats.spearmanr(x[f], x["y_ret_fwd_30"]).statistic
        ci = block_bootstrap(x, lambda z, f=f: stats.spearmanr(z[f], z["y_ret_fwd_30"]).statistic, 150)
        hit = (np.sign(x[f]) == np.sign(x["y_ret_fwd_30"]))[x[f] != 0].mean()
        print(f"  {f:<18} spearman {rho:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]   sign hit rate {100 * hit:.1f}%")


def burst_section(df: pd.DataFrame) -> None:
    s = df[df["score_point"]].dropna(subset=["y_rv_fwd_30"])
    thr = s["y_rv_fwd_30"].quantile(0.99)
    burst = s["y_rv_fwd_30"] > thr
    per_hour = burst.groupby(s["hour_block"]).sum()
    print("\n7. Volatility-burst threshold preview (top 1% of forward 30 s RV, training data)")
    print(f"  threshold {thr:.2e} (about {thr / s['y_rv_fwd_30'].median():.1f}x the median)")
    print(f"  burst seconds are concentrated: the busiest 10% of hours hold "
          f"{100 * per_hour.nlargest(max(1, len(per_hour) // 10)).sum() / per_hour.sum():.0f}% of them")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", default="BTC", choices=sorted(TICK))
    args = parser.parse_args()
    df = load_train(args.symbol)
    print(f"{args.symbol} training split: {len(df):,} rows, {int(df['score_point'].sum()):,} score points, "
          f"{df['system_time'].min():%d %b %H:%M} to {df['system_time'].max():%d %b %H:%M} UTC")
    returns_section(df)
    cont_section(df, args.symbol)
    persistence_section(df, args.symbol)
    seasonality_section(df, args.symbol)
    feature_section(df, args.symbol)
    direction_section(df)
    burst_section(df)


if __name__ == "__main__":
    main()
