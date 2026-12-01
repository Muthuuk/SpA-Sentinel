"""Web app tests: the app must return the same results as the package and the paper."""
import pytest

gradio = pytest.importorskip("gradio")
import app  # noqa: E402


def test_patient_a_matches_paper():
    verdict, gauge, rules, risk, summary = app.assess(*app.load_patient_a())
    assert verdict.startswith("UNCERTAIN")
    assert {"BIOLOGIC", "KIDNEY"} <= set(rules["Rule"])
    assert "Research demonstrator only".upper() in summary.upper()


def test_sepsis_case_overrides_model():
    verdict, *_ = app.assess(*app.load_sepsis_case())
    assert verdict.startswith("POSSIBLE SEPSIS")


def test_roi_tab_matches_paper():
    head, items, yearly = app.roi(1200, 1, 30, 20, 20, 12, 5)
    assert "£109,780" in items.iloc[-1, 1]
    assert "year 5" in head


def test_card_is_created(tmp_path):
    path, _ = app.card(6, 32, "TNFi", "demo line")
    assert path.endswith(".png")
