"""Drives the Streamlit app headlessly with the same fakes as the agent tests."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.test_agent import fakes, fake_api  # noqa: F401  (fixtures)


def test_ui_clear_then_ambiguous(fakes, monkeypatch, tmp_path):
    fake_api(monkeypatch, 80)
    monkeypatch.chdir(tmp_path)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30).run()
    assert not at.exception
    at.text_input(key="req").set_value("Engineer, Texas"); [b for b in at.button if "Build" in b.label][0].click().run()
    assert not at.exception, at.exception
    assert at.session_state["phase"] == "clarify"
    at.text_input[0].set_value("software engineer"); [b for b in at.button if "Continue" in b.label][0].click().run()
    assert not at.exception, at.exception
    assert at.session_state["phase"] == "done"
    assert any("Hiring outlook" in e.value for els in (at.success, at.warning, at.error) for e in els)
    assert any(b.label == "Make another request" for b in at.button)
    [b for b in at.button if b.label == "Make another request"][0].click().run()
    assert not at.exception
    assert at.session_state["phase"] == "input"
    assert at.text_input(key="req").value == ""
