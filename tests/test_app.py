"""Smoke tests for the RetainIQ single-customer dashboard."""

import json
import re

from streamlit.testing.v1 import AppTest

import retainiq.modeling as modeling_mod
from retainiq.config import FINAL_MODEL_PATH, PROJECT_ROOT

APP = str(PROJECT_ROOT / "app" / "app.py")
MODEL = str(FINAL_MODEL_PATH)


def fresh():
    return AppTest.from_file(APP, default_timeout=90).run()


def text(at):
    return " ".join(m.value for m in at.markdown)


def all_text(at):
    parts = [m.value for m in at.markdown]
    parts.extend(i.value for i in at.info)
    parts.extend(c.value for c in at.caption)
    return " ".join(parts)


def probability(at):
    """Churn probability (in %) shown on the result card, or None if missing."""
    match = re.search(r'riq-prob">([\d.]+)%', text(at))
    return float(match.group(1)) if match else None


def chart_text(element):
    proto = element.proto
    for path in (("spec",), ("figure", "spec")):
        obj = proto
        try:
            for name in path:
                obj = getattr(obj, name)
        except AttributeError:
            continue
        if isinstance(obj, str) and obj:
            return obj
    return str(proto)


def charts(at):
    return [chart_text(el) for el in at.get("plotly_chart")]


def test_app_loads_and_scores_valid_probabilities():
    assert FINAL_MODEL_PATH.is_file()
    at = fresh()
    assert not at.exception and not at.error
    assert not at.warning

    probs = [probability(at)]
    at.slider(key="tenure").set_value(60).run()
    probs.append(probability(at))
    at.selectbox(key="contract").select("Two year").run()
    probs.append(probability(at))
    assert all(p is not None and 0.0 <= p <= 100.0 for p in probs)
    assert not at.exception


def test_internet_no_forces_addons_and_presets_rank_correctly():
    at = fresh()
    at.selectbox(key="internet").select("No").run()
    addons = ["security", "backup", "device", "tech", "tv", "movies"]
    assert all(at.selectbox(key=k).value == "No internet service" for k in addons)
    assert not at.exception

    at = fresh()
    at.selectbox(key="customer_preset").select("New fibre customer, month-to-month").run()
    p_high = probability(at)
    at.selectbox(key="customer_preset").select("Long-term customer on a two-year plan").run()
    p_low = probability(at)
    assert p_high is not None and p_low is not None
    assert 0.0 <= p_low < p_high <= 100.0
    assert not at.exception


def test_threshold_toggle_and_unreachable_break_even():
    at = fresh()
    # Default mode is frozen threshold (25.0%)
    assert "25.0%" in text(at)

    # Switch to theoretical break-even mode and verify updates + preset retention
    at.radio(key="threshold_mode").set_value("Theoretical break-even from inputs").run()
    assert "27.8%" in text(at)
    at.number_input(key="offer_cost").set_value(100).run()
    assert "55.6%" in text(at)
    at.slider(key="offer_success").set_value(0.5).run()
    assert "33.3%" in text(at)

    at.selectbox(key="customer_preset").select("New fibre customer, month-to-month").run()
    assert at.number_input(key="offer_cost").value == 100
    assert at.slider(key="offer_success").value == 0.5

    # Local SHAP explanation in log-odds units renders without error
    assert "log-odds" in all_text(at)
    assert len(charts(at)) >= 2

    # Unreachable break-even hides active line cleanly
    at.number_input(key="offer_cost").set_value(1000).run()
    at.number_input(key="retained_value").set_value(50).run()
    at.slider(key="offer_success").set_value(0.05).run()
    assert "No offer priority" in text(at)
    assert not at.exception


def test_app_metadata_warning_only_for_checked_libraries(tmp_path, monkeypatch):
    meta_file = tmp_path / "model_meta.json"
    orig_check = modeling_mod.check_model_metadata
    base_meta = modeling_mod.write_model_metadata(meta_path=meta_file)

    monkeypatch.setattr(
        modeling_mod,
        "check_model_metadata",
        lambda meta_path=meta_file: orig_check(meta_path=meta_file),
    )

    # Python minor version difference alone must NOT warn in the app
    py_diff_meta = json.loads(json.dumps(base_meta))
    py_diff_meta["versions"]["python"] = "3.11.9"
    meta_file.write_text(json.dumps(py_diff_meta))
    at_ok = fresh()
    assert not at_ok.exception and not at_ok.error
    assert not at_ok.warning

    # Changed checked library version MUST trigger the app warning
    lib_diff_meta = json.loads(json.dumps(base_meta))
    lib_diff_meta["versions"]["numpy"] = "0.0.0"
    meta_file.write_text(json.dumps(lib_diff_meta))
    at_warn = fresh()
    assert not at_warn.exception and not at_warn.error
    assert len(at_warn.warning) == 1
    assert "metadata mismatch" in at_warn.warning[0].value
    assert "numpy" in at_warn.warning[0].value
