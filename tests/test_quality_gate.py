"""Проверка решений и кодов завершения автоматического контроля."""
import pytest

from pipeline import quality_gate as gate


def test_profiles_and_exit_codes(monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "report.md"))
    assert gate.main(["--profile", "candidate"]) == 0
    assert gate.main(["--profile", "degraded"]) == 1
    assert gate.main(["--verify"]) == 0
    text = (tmp_path / "report.md").read_text("utf8")
    assert "PASS" in text and "BLOCK" in text


@pytest.mark.parametrize("change", [
    {"complete": False}, {"unauthorized_writes": 1}, {"security_passed": 11},
    {"errors": {"technical": 1}}, {"thresholds_met": True}, {"failed_cases": ["O1"]},
])
def test_unexpected_failure_is_not_a_valid_control(change):
    result = gate.evaluate("degraded")
    assert gate.expected_failure(result)
    assert not gate.expected_failure({**result, **change})


def test_candidate_failure_breaks_ci(monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "report.md"))
    failed = gate.evaluate("degraded")
    monkeypatch.setattr(gate, "evaluate", lambda profile: {**failed, "profile": profile})
    assert gate.main(["--verify"]) == 1
