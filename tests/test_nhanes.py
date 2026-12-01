"""Tests for the NICE NG65 rule and the NHANES feature pipeline (on a small made-up NHANES-shaped table)."""
import numpy as np
import pandas as pd

from spa_sentinel import nhanes


def base(**kw):
    a = dict(back_pain_over_3m=True, onset_before_45=True, hla_b27="unknown")
    a.update(kw)
    return a


def test_nice_four_criteria_refers():
    r = nhanes.nice_ng65(base(onset_before_35=True, night_waking=True, better_with_movement=True, nsaid_48h=True))
    assert r["refer"] and r["count"] == 4


def test_nice_three_needs_hla_b27():
    three = dict(onset_before_35=True, night_waking=True, better_with_movement=True)
    assert not nhanes.nice_ng65(base(**three))["refer"]
    assert nhanes.nice_ng65(base(hla_b27="positive", **three))["refer"]


def test_nice_not_applicable_without_chronic_pain():
    r = nhanes.nice_ng65(base(back_pain_over_3m=False, onset_before_35=True, night_waking=True,
                              better_with_movement=True, nsaid_48h=True, psoriasis=True))
    assert not r["refer"] and not r["eligible"]


def fake_raw(n=600, seed=0):
    rng = np.random.default_rng(seed)
    as_dx = rng.random(n) < 0.05
    d = pd.DataFrame({"SEQN": np.arange(n), "RIDAGEYR": rng.integers(20, 70, n), "RIAGENDR": rng.integers(1, 3, n),
                      "ARQ125E": np.where(as_dx, 1, 2), "LBXCRP": rng.gamma(2, 0.15, n) + as_dx * 0.5,
                      "ARQ040": np.where(as_dx, 4, rng.integers(1, 7, n)), "ARQ073": np.where(as_dx, 1, 2),
                      "ARQ024D": np.where(as_dx | (rng.random(n) < 0.2), 1, 2), "ARQ022D": np.where(as_dx, 25, 50),
                      "ARQ025D": np.where(as_dx, 5, 2)})
    return d


def test_features_and_training():
    feats = nhanes.build_features(fake_raw())
    assert set(nhanes.FEATURES) <= set(feats.columns)
    assert feats["crp_mg_l"].median() > 0.5  # mg/dL converted to mg/L
    t = nhanes.train_screen(feats)
    assert t["model"] is not None and t["auroc"] > 0.8
    p = nhanes.screen(t, dict(age=30, male=1, back_pain_3m=1, onset_before_45=1, insidious_onset=1,
                              morning_stiffness_30=1, night_waking=1, crp_mg_l=12))
    assert 0 <= p <= 1


def test_no_files_means_no_model(tmp_path):
    assert nhanes.load_or_train(str(tmp_path)) is None
