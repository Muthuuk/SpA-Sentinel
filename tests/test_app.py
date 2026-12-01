"""Web app tests: the app must return the same results as the package and the paper."""
import pytest

gradio = pytest.importorskip("gradio")
import app  # noqa: E402


def test_patient_a_matches_paper():
    verdict, gauge, f1, f2, f3, rules, risk, summary = app.assess(*app.load_patient_a())
    assert verdict.startswith("UNCERTAIN")
    assert {"BIOLOGIC", "KIDNEY"} <= set(rules["Rule"])
    assert "Research demonstrator only".upper() in summary.upper()


def test_sepsis_case_overrides_model():
    verdict, *_ = app.assess(*app.load_sepsis_case())
    assert verdict.startswith("POSSIBLE SEPSIS")


def test_roi_tab_matches_paper():
    head, fig, items, yearly = app.roi(1200, 1, 30, 20, 20, 12, 5)
    assert "£109,780" in items.iloc[-1, 1]
    assert "year 5" in head


def test_card_is_created(tmp_path):
    path, _ = app.card(6, 32, "TNFi", "demo line")
    assert path.endswith(".png")


def test_charts_are_returned():
    out = app.assess(*app.load_patient_a())
    assert all(hasattr(f, "savefig") for f in out[2:5])
    assert hasattr(app.flare(9, 5, 3, 4.5, 0.8, 6.5, 6000, 10, True, False)[1], "savefig")


def test_early_detection_tab_refers():
    head, fig, model_md, fig2 = app.early(32, "Male", True, 26, True, True, False, True, True, True, False, False,
                                          False, False, False, False, False, False, "unknown", 8)
    assert head.startswith("### REFER")
    assert hasattr(fig, "savefig")


def test_feedback_text_and_guide():
    """The email fallback names the tool and every rating, and the guide lists each feature."""
    import app
    txt = app.feedback_text("GP", 4, 5, 3, "CRP check", "real data", "Maybe")
    assert "SpA-Sentinel" in txt and "Trust in its advice (1-5): 3" in txt and app.FEEDBACK_EMAIL in txt
    for feature in ["Early detection", "Raised CRP check", "Flare outlook", "Drug choice", "Alert card", "ROI calculator"]:
        assert feature in app.START_MD
