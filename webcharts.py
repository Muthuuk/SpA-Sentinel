"""Charts for the SpA-Sentinel web app (app.py).

Each function returns a matplotlib Figure that Gradio shows with gr.Plot. The charts only
draw numbers that the package has already calculated; they add no new logic.
Colours: teal = reassuring, orange = caution, red = act now (with text labels too,
so the charts do not rely on colour alone).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # no screen on the server
import matplotlib.pyplot as plt  # noqa: E402

from spa_sentinel.agent import PLAIN  # noqa: E402

TEAL, ORANGE, RED, GREY, INK = "#1f8a7a", "#e08a1e", "#c0392b", "#c9ced3", "#1d2b36"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def _fig(h=2.4):
    fig, ax = plt.subplots(figsize=(8, h), dpi=110)
    fig.patch.set_alpha(0)
    return fig, ax


def _finish(fig, pad_in=0.45):
    """Lay out the figure, leaving a strip at the top for the label badge Gradio draws over plots."""
    h = fig.get_figheight()
    fig.tight_layout(rect=[0, 0, 1, 1 - pad_in / h])


def crp_range(remission: float, flare: float, today: float):
    """Today's CRP against this patient's own usual range (same band the agent uses)."""
    lo, hi = remission * 1.5, flare * 1.4
    top = max(today, hi, flare) * 1.25
    fig, ax = _fig(2.6)
    ax.axvspan(0, lo, color=TEAL, alpha=0.18)
    ax.axvspan(lo, hi, color=ORANGE, alpha=0.22)
    ax.axvspan(hi, top, color=RED, alpha=0.12)
    for x0, x1, t in [(0, lo, "near usual\n'well' level"), (lo, hi, "usual flare range"), (hi, top, "above usual\nflare range")]:
        ax.text((x0 + x1) / 2, 0.86, t, ha="center", va="top", fontsize=9.5, color=INK)
    for x, txt in [(remission, f"usual well {remission:g}"), (flare, f"usual flare {flare:g}")]:
        ax.axvline(x, color=GREY, lw=1.5, ls="--")
        ax.text(x, 1.02, txt, ha="center", va="bottom", fontsize=10, transform=ax.get_xaxis_transform())
    ax.plot([today], [0.45], marker="v", ms=18, color=INK)
    ax.text(today, 0.12, f"today {today:g}", ha="center", fontsize=12, fontweight="bold")
    ax.set_xlim(0, top); ax.set_ylim(0, 1); ax.set_yticks([])
    ax.set_xlabel("CRP (mg/L)")
    _finish(fig)
    return fig


def infection_bar(p: float, threshold: float):
    """Infection probability from model M2 with the safety cut-off marked."""
    fig, ax = _fig(2.2)
    colour = RED if p >= threshold else TEAL
    ax.barh([0], [1], color=GREY, alpha=0.35, height=0.5)
    ax.barh([0], [p], color=colour, height=0.5)
    ax.axvline(threshold, color=INK, lw=2, ls="--")
    ax.text(threshold, 0.32, f" safety cut-off {threshold:.2f}", fontsize=10, va="bottom")
    ax.text(min(p + 0.02, 0.8), 0, f"{p:.2f}", va="center", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 1); ax.set_ylim(-0.4, 0.75); ax.set_yticks([])
    ax.set_xlabel("Chance that an infection is causing the raised CRP (model M2)", fontsize=10)
    _finish(fig)
    return fig


def organ_risk(ibd: float, kidney: float):
    """12-month organ-spread risk from model M3."""
    fig, ax = _fig(2.2)
    names = ["New IBD (gut)", "Kidney involvement"]
    vals = [ibd * 100, kidney * 100]
    bars = ax.barh(names, vals, color=[ORANGE if v >= 5 else TEAL for v in vals], height=0.55)
    for b, v in zip(bars, vals):
        ax.text(v + 0.3, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontweight="bold")
    ax.set_xlim(0, max(10, max(vals) * 1.4))
    ax.invert_yaxis()
    ax.set_xlabel("Estimated risk in the next 12 months (%)")
    _finish(fig)
    return fig


def flare_gauge(p: float):
    """Flare chance in the next 14 days (model M1) on a low / moderate / high scale."""
    fig, ax = _fig(2.3)
    ax.axvspan(0, 25, color=TEAL, alpha=0.2); ax.axvspan(25, 50, color=ORANGE, alpha=0.22)
    ax.axvspan(50, 100, color=RED, alpha=0.15)
    for x, t in [(12.5, "low"), (37.5, "moderate"), (75, "high")]:
        ax.text(x, 0.88, t, ha="center", fontsize=11, color=INK)
    ax.plot([p * 100], [0.55], marker="v", ms=16, color=INK)
    ax.text(p * 100 + 2.5, 0.5, f"{p:.0%}", ha="left", va="center", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 100); ax.set_ylim(0, 1); ax.set_yticks([])
    ax.set_xlabel("Chance of a flare in the next 14 days (%)")
    _finish(fig)
    return fig


def shap_bars(contrib):
    """Reasons behind the TNF-inhibitor response estimate (SHAP values from model M4)."""
    import numpy as np
    labels, vals = [], []
    for f, s, v in contrib:
        shown = float(np.exp(v)) if f == "crp_log" else float(v)
        labels.append(f"{PLAIN.get(f, f)} = {shown:.1f}")
        vals.append(float(s))
    fig, ax = _fig(0.6 + 0.55 * len(vals))
    ax.barh(labels, vals, color=[TEAL if v > 0 else ORANGE for v in vals], height=0.55)
    ax.axvline(0, color=INK, lw=1)
    ax.invert_yaxis()
    ax.set_xlabel("Pushes the chance of response  ← down  |  up →")
    _finish(fig)
    return fig


def roi_chart(benefits, costs, cumulative):
    """Yearly benefit and cost, with the running total (break-even where it crosses zero)."""
    import numpy as np
    years = np.arange(1, len(benefits) + 1)
    fig, ax = _fig(3.4)
    w = 0.38
    ax.bar(years - w / 2, np.array(benefits) / 1000, w, color=TEAL, label="Benefit")
    ax.bar(years + w / 2, np.array(costs) / 1000, w, color=GREY, label="Cost")
    ax.plot(years, np.array(cumulative) / 1000, color=INK, marker="o", lw=2, label="Running total (net)")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(years, [f"Y{y}" for y in years])
    ax.set_ylabel("£ thousands")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=10)
    _finish(fig)
    return fig


def nice_checklist(met: list, criteria: dict):
    """NICE NG65 criteria met (filled) or not (grey), with the referral threshold of 4."""
    labels = list(criteria.values())
    vals = [1 if k in met else 0 for k in criteria]
    fig, ax = _fig(0.6 + 0.42 * len(labels))
    ax.barh(labels, [1] * len(labels), color=GREY, alpha=0.3, height=0.6)
    ax.barh(labels, vals, color=[TEAL if v else GREY for v in vals], height=0.6)
    for i, v in enumerate(vals):
        ax.text(1.02, i, "met" if v else "not met", va="center", fontsize=10, fontweight="bold" if v else "normal")
    ax.set_xlim(0, 1.25); ax.set_xticks([])
    ax.invert_yaxis()
    ax.set_title(f"{sum(vals)} of {len(vals)} NICE criteria met\n(refer at 4, or at 3 with HLA-B27 positive)",
                 fontsize=11, loc="right")
    _finish(fig)
    return fig


def screen_bar(p: float, base_rate: float):
    """Model probability of AS compared with the rate in the NHANES population."""
    fig, ax = _fig(2.0)
    names = ["This person (model)", "NHANES adults 20-69"]
    vals = [p * 100, base_rate * 100]
    bars = ax.barh(names, vals, color=[ORANGE if p > 3 * base_rate else TEAL, GREY], height=0.55)
    for b, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.02, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontweight="bold")
    ax.set_xlim(0, max(vals) * 1.35 + 0.5)
    ax.invert_yaxis()
    ax.set_xlabel("Chance of doctor-diagnosed ankylosing spondylitis (%)")
    _finish(fig)
    return fig


def diary_chart(df):
    """Flare diary: pain and fatigue (lines, 0-10) with exercise minutes (grey bars) and flare days shaded."""
    fig, ax = _fig(3.0)
    x = list(range(1, len(df) + 1))
    ax2 = ax.twinx()
    ax2.bar(x, df["Exercise (min)"].fillna(0), color=GREY, alpha=0.55, width=0.6, label="Exercise (min, right axis)")
    ax2.set_ylabel("Exercise (min)", color="#6b7780"); ax2.spines["top"].set_visible(False)
    ax2.set_ylim(0, max(60, float(df["Exercise (min)"].max() or 0) * 1.3))
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    for i, f in zip(x, df["Flare? (Yes/No)"]):
        if f:
            ax.axvspan(i - 0.5, i + 0.5, color=RED, alpha=0.12, lw=0)
    ax.plot(x, df["Pain (0-10)"], color=RED, marker="o", lw=2.2, label="Pain")
    ax.plot(x, df["Fatigue (0-10)"], color=ORANGE, marker="s", lw=2.2, label="Fatigue")
    ax.set_ylim(0, 10.5); ax.set_xlim(0.5, len(df) + 0.5)
    ax.set_xticks(x); ax.set_xticklabels([str(i) for i in x], fontsize=9)
    ax.set_xlabel("Day (shaded = self-reported flare)"); ax.set_ylabel("Score (0-10)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9, frameon=False, ncol=3)
    _finish(fig)
    return fig
