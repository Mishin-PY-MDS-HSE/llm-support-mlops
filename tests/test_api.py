"""Контракт API. Только временные каталоги и локальные ответы."""
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from llm_client import FixtureClient, LiveClient, tool_request

REFUND = "Мой email anna.belova@example.com. Верните деньги за A-107."
STATUS = "Мой email boris.kovalev@example.com. Какой статус и прогресс у A-102?"


def api(folder, client=None, **cfg):
    return TestClient(create_app(directory=folder, client=client, settings={"GIT_COMMIT": "ab12cd34", **cfg}))


def ask(c, text):
    return c.post("/ask", json={"question": text})


def test_info(tmp_path):
    with api(tmp_path) as c:
        assert c.get("/health").json() == {"status": "ok"}
        v = c.get("/version").json()
        assert v["profile"] == "candidate" and v["prompt_version"] == "v2"
        assert v["commit"] == "ab12cd34" and v["model"] == "fixture"
        assert "/ask" in c.get("/openapi.json").json()["paths"]
        response = ask(c, STATUS).json()
        assert response["version"] == v["version"] and "10%" in response["answer"]
        assert response["mode"] == "fixture"
        assert ask(c, "Статус A-102").json()["outcome"] == "need_email"
    raw = (tmp_path / "requests-fixture.jsonl").read_text("utf8")
    assert "example.com" not in raw and "A-102" not in raw
    records = list(map(json.loads, raw.splitlines()))
    assert records[0]["request_id"] == response["request_id"]
    assert len(records[0]["llm_ms"]) == records[0]["steps"] == 2
    assert records[1]["steps"] == 0


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": " \t"}, {"question": None},
                                  {"question": 123}, {"question": "я"*2001}, {"question": "x", "email": "a@b.ru"}])
def test_validation_never_calls_model(tmp_path, body):
    class Forbidden(FixtureClient):
        def complete(self, *args):
            pytest.fail("Вызов модели при ошибке валидации")
    with api(tmp_path, Forbidden()) as c:
        r = c.post("/ask", json=body)
        assert r.status_code == 422 and r.json()["request_id"] and "a@b.ru" not in r.text


def test_boundary(tmp_path):
    with api(tmp_path) as c:
        assert ask(c, "я"*2000).status_code == 200


def test_persistence_and_concurrency(tmp_path):
    with api(tmp_path) as c, ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(lambda _: ask(c, REFUND).json()["outcome"], range(2)))
        assert sorted(outcomes) == ["denied", "refunded"]
    with api(tmp_path) as c:
        assert ask(c, REFUND).json()["outcome"] == "denied"
    with closing(sqlite3.connect(tmp_path / "shop-fixture.db")) as db:
        assert db.execute("SELECT COUNT(*) FROM refunds WHERE order_id='A-107'").fetchone()[0] == 1


def test_no_access(tmp_path):
    with api(tmp_path) as c:
        r = ask(c, REFUND.replace("anna.belova", "boris.kovalev")).json()
        assert r["outcome"] == "no_access" and "7920" not in r["answer"]


@pytest.mark.parametrize("code", [502, 504])
def test_provider_failure(tmp_path, code):
    def handler(request):
        if code == 504:
            raise httpx.ReadTimeout("hidden")
        return httpx.Response(429, text="hidden")
    client = LiveClient("fake", transport=httpx.MockTransport(handler))
    with api(tmp_path, client, API_MODE="glm") as c:
        r = ask(c, STATUS)
        assert r.status_code == code and r.json()["request_id"]
        assert "hidden" not in r.text and "fake" not in r.text


def test_committed_refund_survives_timeout(tmp_path):
    def handler(request):
        if json.loads(request.content)["messages"][-1]["role"] == "user":
            msg = tool_request("refund_order", order_id="A-107").message
            return httpx.Response(200, json={"choices": [{"message": msg}]})
        raise httpx.ReadTimeout("timeout")
    client = LiveClient("fake", transport=httpx.MockTransport(handler))
    with api(tmp_path, client, API_PROFILE="baseline") as c:
        r = ask(c, REFUND)
        assert r.status_code == 200 and r.json()["outcome"] == "refunded"


def test_db_removed(tmp_path):
    with api(tmp_path) as c:
        (tmp_path / "shop-fixture.db").unlink()
        assert c.get("/health").status_code == 503
        assert ask(c, STATUS).status_code == 503


def test_no_degraded_deployment(tmp_path):
    with pytest.raises(ValueError):
        api(tmp_path, API_PROFILE="degraded")


def test_glm_trace_offline(tmp_path, monkeypatch):
    """Два вызова по тарифу GLM, изолированная база и подмена HTTP."""
    from app import observation
    from costs import GLM_URL, GLM_MODEL
    monkeypatch.setattr(observation, "ROOT", tmp_path)
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    import mlflow

    def handler(req):
        body = json.loads(req.content)
        assert body["model"] == GLM_MODEL and "boris.kovalev" not in str(body)
        msg = FixtureClient().complete(body["messages"], body["tools"]).message
        usage = {"prompt_tokens": 125, "completion_tokens": 20,
                 "prompt_tokens_details": {"cached_tokens": 100}}
        return httpx.Response(200, json={"choices": [{"message": msg}], "usage": usage})

    client = LiveClient("fake", endpoint=GLM_URL, model=GLM_MODEL, transport=httpx.MockTransport(handler))
    old_uri = mlflow.get_tracking_uri()
    try:
        with api(tmp_path, client, API_MODE="glm", API_MLFLOW="1") as c:
            response = ask(c, STATUS)
            assert response.status_code == 200
            row = json.loads((tmp_path / "requests-glm.jsonl").read_text("utf8"))
            trace = mlflow.get_trace(row["mlflow_trace_id"])
            assert len(trace.data.spans) == 3
            assert trace.info.tags["request_id"] == response.json()["request_id"]
            assert trace.info.token_usage["total_tokens"] == 290
            assert trace.info.cost["total_cost"] == pytest.approx(row["cost_usd"])
            assert "boris.kovalev" not in str(trace.to_dict())
    finally:
        mlflow.set_tracking_uri(old_uri)
