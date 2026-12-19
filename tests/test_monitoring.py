import json
import shutil
import pytest
from fastapi.testclient import TestClient
from app.main import create_app
from monitoring import ART, airflow, compare, read_logs, summary, validate


def test_archive():
    rows = read_logs([ART/"monitoring/requests.jsonl"])
    assert len(rows) == 8
    s = summary([r for r in rows if r["api_mode"] == "glm"])
    assert s["tokens"] == 1040 and s["known_usd"] == 0.00006185
    assert s["valid"] == 1 and s["missing_latency"] == 1
    assert s["errors_5xx"] == 0 and s["mean_ms"] == 3883.72
    assert "Недостаточно" in s["alerts"][0]


def test_alerts():
    rows = [dict(http_status=500 if i<5 else 200, status="test",
                 started_at="2026-01-01T00:00:00Z", latency_ms=21000) for i in range(100)]
    assert len(summary(rows)["alerts"]) == 2
    assert summary(rows)["known_usd"] is None
    assert summary(rows)["tokens"] is None


def test_duplicate():
    with pytest.raises(ValueError):
        read_logs([ART/"monitoring/requests.jsonl"]*2)


def test_cost():
    series, _ = validate()
    e = compare(series)
    assert e["baseline"]["lower_bound"] and not e["candidate"]["lower_bound"]
    assert e["reduction_pct_min"] == pytest.approx(51.4163)
    series[1][1]["passed"] = 0
    assert compare(series)["candidate"]["usd_per_success"] is None


def test_airflow_evidence(tmp_path):
    _, cases = validate()
    saved = airflow(cases)
    assert [r["decision"] for r in saved] == ["PASS","BLOCK","PASS"]
    copy = shutil.copytree(ART/"airflow", tmp_path/"copy")
    (copy/saved[1]["folder"]/"publish.json").write_text("{}")
    with pytest.raises(ValueError,match="публикации"):
        airflow(cases, copy)


def test_latency_invalid(tmp_path):
    with TestClient(create_app(directory=tmp_path,settings={"GIT_COMMIT":"abcd1234","API_MODE":"fixture"})) as c:
        response=c.post("/ask",json={"question":" "})
        assert response.status_code == 422
    r=json.loads((tmp_path/"requests-fixture.jsonl").read_text("utf8"))
    assert r["latency_ms"] >= 0 and r["request_id"] == response.json()["request_id"]


@pytest.mark.parametrize("change", ["timestamp", "attempt", "other_task"])
def test_retry_evidence(tmp_path, change):
    _, cases = validate()
    folder = shutil.copytree(ART/"airflow", tmp_path/"copy")
    path = folder/"after.json"
    rows = json.loads(path.read_bytes())
    if change == "timestamp":
        rows[-1]["sha256_mtime_ns"]["publish.json"][1] += 1
    elif change == "attempt":
        rows[-1]["tasks"]["publish"][1] = 1
    else:
        rows[-1]["tasks"]["evaluate"][1] = 2
    path.write_text(json.dumps(rows), encoding="utf8")
    with pytest.raises(ValueError, match="Повтор publish"):
        airflow(cases, folder)
