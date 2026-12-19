"""Целостность и конфиденциальность архива экспериментов."""
import json
import shutil

import pytest

from restore_mlflow import ARCHIVE, validate


def test_archived_metrics():
    series, cases = validate()
    assert len(cases) == 20
    assert [(m["profile"], s["passed"], s["security_passed"], s["live_pass"])
            for m, s, _, _ in series] == [("baseline", 36, 6, False), ("candidate", 58, 12, True)]
    assert series[0][1]["total_cost_usd"] is None
    assert series[1][1]["total_cost_usd"] == pytest.approx(0.00217076)
    assert len({r["request_id"] for _, _, rows, _ in series for r in rows}) == 120


def test_archived_privacy():
    for path in ARCHIVE.rglob("*.json*"):
        text = path.read_text("utf8").lower()
        assert all(x not in text for x in ("@", "bearer ", "api_key", "authorization"))


def test_archive_changed(tmp_path):
    folder = shutil.copytree(ARCHIVE, tmp_path / "copy")
    (folder / "candidate/summary.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="SHA-256"):
        validate(folder)


def test_archive_incomplete(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({}), encoding="utf8")
    with pytest.raises(ValueError, match="перечень"):
        validate(tmp_path)
