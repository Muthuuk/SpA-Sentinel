"""Flare diary: daily self-reports, an early-warning check, self-care advice and a clinician summary.

How the early warning works
---------------------------
The check compares the latest day with the person's OWN usual level (the average of the earlier
days in the diary), not with population averages. It looks for the changes that a study of daily
smartphone diaries in axial spondyloarthritis found on the day before a flare started: more pain,
more fatigue, more anti-inflammatory painkiller use and less exercise (Project Nightingale,
Royal National Hospital for Rheumatic Diseases, Bath; Barnett, Ng and Sengupta, Rheumatol Adv
Pract 2021, and the follow-up analysis of flare onset). Longer morning stiffness and worse sleep
are added as supporting signs.

It is a transparent points score, not a trained model: no open daily AS diary dataset exists yet.
The Bath diary data are available on request for research, and a trained model can replace the
points once they are obtained. Red-flag symptoms always override the score.

The sample diaries are MADE-UP, for demonstration only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import pandas as pd

COLUMNS = ["Day", "Pain (0-10)", "Fatigue (0-10)", "Morning stiffness (min)", "Sleep quality (0-10)",
           "Anti-inflammatory doses", "Exercise (min)", "Flare? (Yes/No)"]

# Red flags: each needs prompt medical help whatever the score says.
RED_FLAGS = {
    "eye": ("Painful red eye, light sensitivity or blurred vision",
            "This may be uveitis (eye inflammation). Get your eye checked the same day: eye casualty or urgent GP."),
    "neuro": ("New numbness or weakness in the legs, or loss of bladder or bowel control",
              "This can be a spinal emergency. Call 999 or go to A&E now."),
    "fever": ("Fever, shivering or feeling very unwell (especially on a biologic)",
              "This may be an infection. Contact your GP or NHS 111 today; if very unwell call 999. Do not wait for the flare to settle."),
    "bowel": ("New diarrhoea, blood in stools or tummy pain lasting more than a week",
              "This may be inflammatory bowel disease, which is linked to AS. Tell your GP or rheumatology team this week."),
    "chest": ("Chest pain or breathlessness",
              "Chest pain needs to be checked urgently: call 999 if severe or with breathlessness, otherwise NHS 111."),
}


def _num(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the expected columns, drop empty rows and turn the numbers into numbers."""
    df = pd.DataFrame(df).copy()
    df = df.reindex(columns=COLUMNS)
    num_cols = COLUMNS[1:7]
    df = df.dropna(how="all", subset=num_cols)
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Flare? (Yes/No)"] = df["Flare? (Yes/No)"].fillna("No").astype(str).str.strip().str.lower().isin(["yes", "y", "1", "true"])
    return df.reset_index(drop=True)


@dataclass
class DiaryResult:
    level: str                     # "Not enough data", "Low", "Watch", "High", "In a flare"
    points: int
    reasons: List[str] = field(default_factory=list)
    advice: List[str] = field(default_factory=list)
    urgent: List[str] = field(default_factory=list)
    baseline: Dict[str, float] = field(default_factory=dict)
    latest: Dict[str, float] = field(default_factory=dict)
    flare_days: int = 0
    days: int = 0


ADVICE = {
    "Low": ["Keep to your usual routine, including daily stretching and exercise.",
            "Keep taking your medicines as prescribed.",
            "Carry on filling in the diary: it helps you and your team spot changes early."],
    "Watch": ["Your diary shows early changes that sometimes come before a flare.",
              "Keep moving gently every day: stretching, walking or swimming usually helps more than resting.",
              "Pace yourself: plan rest breaks and avoid overdoing it.",
              "Use heat (a warm bath or heat pack) for stiffness.",
              "Take anti-inflammatory painkillers only as your doctor has advised; do not take more than the stated dose.",
              "If things keep getting worse over the next 2-3 days, contact your rheumatology advice line."],
    "High": ["Your diary shows the pattern often seen as a flare starts.",
             "Contact your rheumatology advice line or specialist nurse in the next day or two, and mention this diary.",
             "Keep gentle movement going, use heat and pace your activities.",
             "Take painkillers only as your doctor has advised; do not change your biologic or other medicines without advice.",
             "Check the red-flag list: those symptoms need help sooner."],
    "In a flare": ["You have recorded a flare. Most settle within days, but tell your team if it lasts more than a week or is unusually severe.",
                   "Keep gently moving, use heat, rest when you need to, and take medicines as advised.",
                   "Contact your rheumatology advice line if this flare is worse or longer than your usual ones, or keeps coming back."],
}


def assess(df: pd.DataFrame, red_flags: List[str] | None = None) -> DiaryResult:
    """Early-warning check on a diary (one row per day, oldest first)."""
    d = tidy(df)
    urgent = [RED_FLAGS[k][1] for k in (red_flags or []) if k in RED_FLAGS]
    if len(d) < 5:
        return DiaryResult("Not enough data", 0, ["Enter at least 5 days so your usual level can be worked out."],
                           [], urgent, days=len(d))
    base, last = d.iloc[:-1], d.iloc[-1]
    b = {c: float(base[c].mean()) for c in COLUMNS[1:7]}
    L = {c: _num(last[c], b[c]) for c in COLUMNS[1:7]}
    pts, why = 0, []

    def rise(col, big, small, label):
        nonlocal pts
        delta = L[col] - b[col]
        if delta >= big:
            pts += 2; why.append(f"{label} is up by {delta:.1f} on your usual {b[col]:.1f}")
        elif delta >= small:
            pts += 1; why.append(f"{label} is up a little ({L[col]:.0f} vs usual {b[col]:.1f})")

    rise("Pain (0-10)", 2, 1, "Pain")
    rise("Fatigue (0-10)", 2, 1, "Fatigue")
    if L["Anti-inflammatory doses"] - b["Anti-inflammatory doses"] >= 1:
        pts += 1; why.append(f"More anti-inflammatory doses than usual ({L['Anti-inflammatory doses']:.0f} vs {b['Anti-inflammatory doses']:.1f})")
    if b["Exercise (min)"] > 0 and L["Exercise (min)"] <= 0.5 * b["Exercise (min)"]:
        pts += 1; why.append(f"Exercise has dropped ({L['Exercise (min)']:.0f} min vs usual {b['Exercise (min)']:.0f})")
    if L["Morning stiffness (min)"] - b["Morning stiffness (min)"] >= 30:
        pts += 1; why.append(f"Morning stiffness is {L['Morning stiffness (min)'] - b['Morning stiffness (min)']:.0f} minutes longer than usual")
    if b["Sleep quality (0-10)"] - L["Sleep quality (0-10)"] >= 2:
        pts += 1; why.append(f"Sleep is worse than usual ({L['Sleep quality (0-10)']:.0f} vs {b['Sleep quality (0-10)']:.1f})")

    if bool(last["Flare? (Yes/No)"]):
        level = "In a flare"
    else:
        level = "High" if pts >= 4 else "Watch" if pts >= 2 else "Low"
    if not why:
        why = ["Today is close to your usual level on every measure."]
    return DiaryResult(level, pts, why, ADVICE[level], urgent, b, L,
                       int(d["Flare? (Yes/No)"].sum()), len(d))


def clinician_summary(df: pd.DataFrame, r: DiaryResult) -> str:
    """Short text a patient can share with their rheumatology team (no identifying details)."""
    if r.level == "Not enough data":
        return "Not enough diary days to summarise (at least 5 are needed)."
    b, L = r.baseline, r.latest
    lines = [
        f"SpA-Sentinel flare diary summary ({r.days} days, {r.flare_days} self-reported flare day(s))",
        f"Early-warning level: {r.level} ({r.points} points)",
        "",
        "Latest day vs usual (average of earlier days):",
        f"  Pain {L['Pain (0-10)']:.0f}/10 (usual {b['Pain (0-10)']:.1f}); fatigue {L['Fatigue (0-10)']:.0f}/10 (usual {b['Fatigue (0-10)']:.1f})",
        f"  Morning stiffness {L['Morning stiffness (min)']:.0f} min (usual {b['Morning stiffness (min)']:.0f}); sleep {L['Sleep quality (0-10)']:.0f}/10 (usual {b['Sleep quality (0-10)']:.1f})",
        f"  Anti-inflammatory doses {L['Anti-inflammatory doses']:.0f} (usual {b['Anti-inflammatory doses']:.1f}); exercise {L['Exercise (min)']:.0f} min (usual {b['Exercise (min)']:.0f})",
        "",
        "What changed: " + "; ".join(r.reasons),
    ]
    if r.urgent:
        lines += ["", "RED FLAGS reported: " + " | ".join(r.urgent)]
    lines += ["", "Generated by a research prototype (not a medical device). For discussion with the clinical team only."]
    return "\n".join(lines)


def _diary(rows) -> pd.DataFrame:
    return pd.DataFrame([[f"Day {i + 1}", *r] for i, r in enumerate(rows)], columns=COLUMNS)


# Made-up example diaries (14 days each): pain, fatigue, stiffness, sleep, NSAID doses, exercise, flare
SAMPLES = {
    "Steady fortnight": _diary([
        [3, 3, 30, 7, 1, 30, "No"], [3, 4, 30, 7, 1, 30, "No"], [2, 3, 25, 8, 1, 35, "No"], [3, 3, 30, 7, 1, 30, "No"],
        [4, 4, 35, 6, 1, 20, "No"], [3, 3, 30, 7, 1, 30, "No"], [3, 3, 25, 7, 1, 40, "No"], [2, 3, 25, 8, 1, 30, "No"],
        [3, 4, 30, 7, 1, 30, "No"], [3, 3, 30, 7, 1, 25, "No"], [3, 3, 30, 7, 1, 30, "No"], [2, 3, 25, 7, 1, 35, "No"],
        [3, 3, 30, 7, 1, 30, "No"], [3, 4, 30, 7, 1, 30, "No"]]),
    "Flare building": _diary([
        [3, 3, 30, 7, 1, 30, "No"], [3, 3, 30, 7, 1, 35, "No"], [2, 3, 25, 8, 1, 30, "No"], [3, 4, 30, 7, 1, 30, "No"],
        [3, 3, 30, 7, 1, 30, "No"], [3, 3, 30, 7, 1, 30, "No"], [2, 3, 25, 7, 1, 35, "No"], [3, 3, 30, 7, 1, 30, "No"],
        [3, 4, 35, 7, 1, 30, "No"], [3, 3, 30, 7, 1, 30, "No"], [4, 4, 40, 6, 1, 25, "No"], [4, 5, 45, 6, 2, 20, "No"],
        [5, 5, 50, 5, 2, 15, "No"], [6, 6, 75, 4, 2, 10, "No"]]),
    "In a flare": _diary([
        [3, 3, 30, 7, 1, 30, "No"], [3, 3, 30, 7, 1, 30, "No"], [3, 4, 30, 7, 1, 30, "No"], [2, 3, 25, 8, 1, 35, "No"],
        [3, 3, 30, 7, 1, 30, "No"], [3, 3, 30, 7, 1, 30, "No"], [4, 4, 40, 6, 1, 25, "No"], [5, 5, 50, 5, 2, 15, "No"],
        [7, 7, 90, 4, 2, 5, "Yes"], [8, 7, 120, 3, 2, 0, "Yes"], [7, 7, 100, 4, 2, 5, "Yes"], [6, 6, 75, 5, 2, 10, "Yes"],
        [5, 5, 60, 5, 2, 15, "Yes"], [4, 5, 45, 6, 1, 20, "Yes"]]),
}
