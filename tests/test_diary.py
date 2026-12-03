"""Flare diary: the early-warning levels behave as described in the user guide."""
from spa_sentinel import diary


def test_sample_levels():
    assert diary.assess(diary.SAMPLES["Steady fortnight"]).level == "Low"
    building = diary.assess(diary.SAMPLES["Flare building"])
    assert building.level == "High" and building.points >= 4
    assert any("Pain" in r for r in building.reasons) and any("Exercise" in r for r in building.reasons)
    assert diary.assess(diary.SAMPLES["In a flare"]).level == "In a flare"


def test_short_diary_and_red_flags():
    r = diary.assess(diary.SAMPLES["Steady fortnight"].head(3), ["neuro"])
    assert r.level == "Not enough data"
    assert any("999" in u for u in r.urgent)  # red flags are shown even when the diary is too short


def test_summary_has_no_crash_and_mentions_level():
    df = diary.SAMPLES["Flare building"]
    r = diary.assess(df, ["eye"])
    s = diary.clinician_summary(df, r)
    assert "Early-warning level: High" in s and "RED FLAGS" in s


def test_messy_input_is_tidied():
    df = diary.SAMPLES["Steady fortnight"].astype(str)
    df.loc[2, "Pain (0-10)"] = "abc"           # a typing mistake is ignored, not a crash
    assert diary.assess(df).level in {"Low", "Watch"}
