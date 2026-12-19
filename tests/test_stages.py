"""Проверки конвейера вне Airflow."""
import json

import pytest

from pipeline.stages import run, STEPS


def test_repeat_preserves_reports(tmp_path):
    for step in STEPS:
        assert run(step, "candidate", "ok", tmp_path)
    folder = tmp_path / "ok"
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}
    assert len(before) == 4
    for step in STEPS:
        assert run(step, "candidate", "ok", tmp_path)
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}
    assert json.loads(before["publish.json"][0])["live_release"] is False


def test_degraded_cannot_publish(tmp_path):
    for step in STEPS:
        assert run(step, "degraded", "bad", tmp_path) == (step in ("prepare", "evaluate"))
    assert not (tmp_path / "bad/publish.json").exists()
    result = json.loads((tmp_path / "bad/validate.json").read_bytes())
    assert result["decision"] == "BLOCK" and result["summary"]["passed"] == 48


def test_cannot_skip_validate(tmp_path):
    for step in STEPS[:2]:
        run(step, "candidate", "skip", tmp_path)
    with pytest.raises(ValueError):
        run("publish", "candidate", "skip", tmp_path)
    assert not (tmp_path / "skip/publish.json").exists()


def test_changed_inputs_rejected(tmp_path):
    run("prepare", "candidate", "same", tmp_path)
    with pytest.raises(ValueError):
        run("prepare", "degraded", "same", tmp_path)


def test_cannot_change_results(tmp_path):
    for step in STEPS[:3]:
        run(step, "candidate", "edit", tmp_path)
    f = tmp_path / "edit/evaluate.json"
    rows = json.loads(f.read_bytes())
    rows[0]["passed"] = False
    f.write_text(json.dumps(rows), encoding="utf8")
    with pytest.raises(ValueError):
        run("publish", "candidate", "edit", tmp_path)
    assert not (tmp_path / "edit/publish.json").exists()
