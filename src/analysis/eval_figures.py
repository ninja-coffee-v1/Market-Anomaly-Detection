"""Evaluation figures for the model ladder, drawn from the evaluation reports.

Usage, from the repo root, once the evaluation runs exist:
    python -m src.analysis.eval_figures --symbol BTC

The reports are read from reports/eval/ (by default the full ladder run and
the autoencoder run on validation). Three figures are written to
reports/figures/, each in a light and a dark version, together with a CSV of
the values plotted so that nothing depends on reading colour alone:

  {SYMBOL}_eval_lift        lift on natural volatility bursts, with 95% intervals.
  {SYMBOL}_eval_recall      recall against injection strength, one panel per type.
  {SYMBOL}_eval_lead_time   the lead time of each burst onset that had an alert in
                            the previous 300 s, one row per detector.

The lead times are drawn as individual dots rather than a histogram, because
each detector pairs with only 6 to 46 onsets, which is too few for bins to
mean much.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.labels.inject import TYPES  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "reports" / "eval"
FIG_DIR = ROOT / "reports" / "figures"
DEFAULT_REPORTS = ("validation_ladder_wholetick", "validation_ae_w30_b16")

# Each detector keeps the same colour in every figure. The four ladder rungs take
# the first four categorical slots of the dataviz reference palette, in order,
# which was validated for both modes (adjacent CVD separation of at least 11).
# The baselines are drawn in the secondary ink, so they read as reference marks.
LADDER = {"robust_z_60m": "rolling z-score", "iforest_t300_s256": "Isolation Forest",
          "bocpd_h30m": "BOCPD", "ae_w30_b16": "autoencoder"}
BASELINES = {"random": "random", "max_abs_z": "max |z|", "recent_vol": "recent volatility"}
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink_2": "#666666", "grid": "#e7e7e7",
              "axis": "#c2c2c2", "series": ["#257de0", "#f47230", "#00b894", "#f2a600"]},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink_2": "#9c9c9c", "grid": "#303030",
             "axis": "#474747", "series": ["#338ced", "#e76624", "#00a888", "#d28e05"]},
}
TYPE_TITLES = {"depth_withdrawal": "Depth withdrawal", "trade_burst": "Trade burst",
               "liquidity_collapse": "Liquidity collapse", "price_jump": "Price jump"}
LINE_W = 1.5      # points, which is about 2px at the 150 dpi used here.
MARKER = 5        # points, which is about 10px, above the 8px minimum.


def colour(name: str, th: dict) -> str:
    return th["series"][list(LADDER).index(name)] if name in LADDER else th["ink_2"]


def label(name: str) -> str:
    return LADDER.get(name) or BASELINES.get(name, name)


def load_reports(symbol: str, tags: list[str]) -> dict:
    """Merge the detectors from several reports. A detector that appears in more
    than one report (the baselines) is taken from the first, as every run uses
    the same frozen thresholds and gives the same values for it."""
    merged = {}
    for tag in tags:
        report = json.loads((EVAL_DIR / f"{symbol}_{tag}.json").read_text())
        for name, d in report["detectors"].items():
            merged.setdefault(name, d)
    order = [n for n in list(BASELINES) + list(LADDER) if n in merged]
    return {n: merged[n] for n in order}


def style(ax, th: dict) -> None:
    ax.set_facecolor(th["surface"])
    ax.tick_params(colors=th["ink_2"], labelsize=8.5, length=0)
    ax.grid(True, color=th["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(th["axis"])
        ax.spines[side].set_linewidth(0.8)


def titles(fig, th: dict, title: str, subtitle: str) -> None:
    """Place the title and subtitle by fixed offsets in inches, so the spacing
    is the same whatever the figure's height."""
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.1 / h, title, color=th["ink"], fontsize=12, va="top", ha="left")
    fig.text(0.012, 1 - 0.38 / h, subtitle, color=th["ink_2"], fontsize=9, va="top", ha="left")


def save(fig, th_name: str, th: dict, stem: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(th["surface"])
    path = FIG_DIR / f"{stem}{'' if th_name == 'light' else '_dark'}.png"
    fig.savefig(path, dpi=150, facecolor=th["surface"])
    plt.close(fig)
    return path


# ---------------------------------------------------------------- figures

def lift_figure(dets: dict, th: dict, symbol: str):
    names = list(dets)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(names) + 1.6))
    fig.subplots_adjust(left=0.2, right=0.97, top=0.8, bottom=0.14)
    style(ax, th)
    ax.grid(axis="y", visible=False)
    for i, name in enumerate(names[::-1]):
        lift = dets[name]["natural"]["all"]["lift"]
        lo, hi = lift["ci95"]
        c = colour(name, th)
        ax.plot([lo, hi], [i, i], color=c, linewidth=LINE_W, solid_capstyle="round")
        ax.plot(lift["point"], i, "o", color=c, markersize=MARKER + 1,
                markeredgecolor=th["surface"], markeredgewidth=1.2, zorder=3)
        ax.text(hi + 1.2, i, f"{lift['point']:.1f}", color=th["ink"], fontsize=8.5, va="center")
    ax.set_yticks(range(len(names)), [label(n) for n in names[::-1]], color=th["ink"])
    ax.set_xlim(0, None)
    ax.set_xlabel("Lift: P(burst within 30 s | alert) / P(burst)", color=th["ink_2"], fontsize=9)
    titles(fig, th, f"{symbol} validation: lift on natural volatility bursts",
           "Point estimate and 1-hour block-bootstrap 95% interval, at 10 alerts per day. "
           "Grey rows are baselines.")
    return fig


def recall_figure(dets: dict, th: dict, symbol: str):
    names = [n for n in dets if n in LADDER] + ["random"]
    factors = [float(f) for f in dets[names[0]]["synthetic_factors"]["by_factor"]]
    fig, axes = plt.subplots(1, len(TYPES), figsize=(11, 4.0), sharey=True)
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.06, right=0.99, top=1 - 1.15 / h, bottom=0.6 / h, wspace=0.12)
    for ax, typ in zip(axes, TYPES):
        style(ax, th)
        ax.axhline(0.5, color=th["axis"], linewidth=0.8, zorder=1)
        ax.axvline(1.0, color=th["axis"], linewidth=0.8, zorder=1)
        # Lines with any detections are drawn last, so that the many lines at
        # zero do not hide them.
        order = sorted(names, key=lambda n: sum(
            v["by_type"].get(typ, 0) for v in dets[n]["synthetic_factors"]["by_factor"].values()))
        for name in order:
            by = dets[name]["synthetic_factors"]["by_factor"]
            y = [by[k]["by_type"].get(typ, np.nan) for k in by]
            base = name == "random"
            ax.plot(factors, y, color=colour(name, th), linewidth=1.0 if base else LINE_W,
                    marker="o", markersize=3.5 if base else MARKER, markeredgecolor=th["surface"],
                    markeredgewidth=1.0, solid_joinstyle="round", zorder=2 if base else 3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(factors, [f"x{f:g}" for f in factors])
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(TYPE_TITLES[typ], color=th["ink"], fontsize=10, loc="left")
    axes[0].set_ylabel("Recall (40 injections per point)", color=th["ink_2"], fontsize=9)
    axes[0].text(0.27, 0.53, "S1 needs 0.5 at x1", color=th["ink_2"], fontsize=7.5)   # Left side, clear of every line.
    fig.supxlabel("Strength relative to medium (x1 = the natural 99.9th percentile)",
                  color=th["ink_2"], fontsize=9, y=0.02)
    handles = [plt.Line2D([], [], color=colour(n, th), linewidth=1.0 if n == "random" else LINE_W,
                          marker="o", markersize=4) for n in names]
    fig.legend(handles, [label(n) for n in names], loc="upper left", ncol=len(names), frameon=False,
               fontsize=8.5, labelcolor=th["ink"], bbox_to_anchor=(0.006, 1 - 0.62 / h))   # Its own row, below the subtitle.
    titles(fig, th, f"{symbol} validation: recall of injected anomalies against strength",
           "At the frozen 10-per-day threshold. Same sites at every strength, so the comparison is paired.")
    return fig


def lead_figure(dets: dict, th: dict, symbol: str):
    names = list(dets)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(names) + 1.6))
    fig.subplots_adjust(left=0.2, right=0.83, top=0.8, bottom=0.14)
    style(ax, th)
    ax.grid(axis="y", visible=False)
    rng = np.random.default_rng(0)            # A small, fixed vertical jitter, so tied leads stay visible.
    for i, name in enumerate(names[::-1]):
        lt = dets[name]["natural"]["all"]["lead_time"]
        leads = np.asarray(lt["leads_s"], dtype=float)
        jitter = rng.uniform(-0.15, 0.15, len(leads))
        ax.plot(leads, i + jitter, "o", color=colour(name, th), markersize=MARKER - 0.5,
                markeredgecolor=th["surface"], markeredgewidth=0.8, alpha=0.9)
        ax.text(312, i, f"{len(leads)} of {lt['onsets']} ({lt['share_within_300s']:.0%})",
                color=th["ink"], fontsize=8.5, va="center")
    ax.set_yticks(range(len(names)), [label(n) for n in names[::-1]], color=th["ink"])
    ax.set_xlim(-5, 305)
    ax.set_xticks([0, 30, 60, 120, 180, 240, 300])
    ax.set_xlabel("Seconds from the most recent alert to the burst onset", color=th["ink_2"], fontsize=9)
    ax.text(312, len(names) - 0.4, "onsets with an alert\nin the previous 300 s", color=th["ink_2"],
            fontsize=7.5, va="bottom")
    titles(fig, th, f"{symbol} validation: how long before a burst the last alert came",
           "One dot per burst onset with an alert in the previous 300 s. "
           "Random alerts show what chance alone gives.")
    return fig


# ---------------------------------------------------------------- tables

def tables(dets: dict) -> dict[str, pd.DataFrame]:
    lift = pd.DataFrame([{"detector": n, "lift": d["natural"]["all"]["lift"]["point"],
                          "ci_low": d["natural"]["all"]["lift"]["ci95"][0],
                          "ci_high": d["natural"]["all"]["lift"]["ci95"][1]} for n, d in dets.items()])
    recall = pd.DataFrame([{"detector": n, "factor": float(f), "type": typ, "recall": v["by_type"].get(typ)}
                           for n, d in dets.items() for f, v in d["synthetic_factors"]["by_factor"].items()
                           for typ in TYPES])
    lead = pd.DataFrame([{"detector": n, "lead_s": x} for n, d in dets.items()
                         for x in d["natural"]["all"]["lead_time"]["leads_s"]])
    return {"lift": lift, "recall": recall, "lead_time": lead}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", default="BTC")
    parser.add_argument("--reports", nargs="+", default=list(DEFAULT_REPORTS),
                        help="report tags under reports/eval/, as {SYMBOL}_{tag}.json")
    args = parser.parse_args()
    dets = load_reports(args.symbol, args.reports)
    stems = {"lift": lift_figure, "recall": recall_figure, "lead_time": lead_figure}
    for key, draw in stems.items():
        stem = f"{args.symbol}_eval_{key}"
        for th_name, th in THEMES.items():
            print(f"  [figure] {save(draw(dets, th, args.symbol), th_name, th, stem).relative_to(ROOT)}")
    for key, df in tables(dets).items():
        path = FIG_DIR / f"{args.symbol}_eval_{key}.csv"
        df.to_csv(path, index=False)
        print(f"  [table]  {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
