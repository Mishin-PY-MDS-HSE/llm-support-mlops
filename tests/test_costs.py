"""Проверки на искусственном HTTP-ответе. Реальные ключи и сеть не нужны."""

import json
from contextlib import closing

import httpx
import pytest

from agent import Session, run_turn
from compare_costs import compare
from costs import GLM_MODEL, GLM_URL, TARIFF, cost_summary, price_call
from llm_client import LiveClient, read_glm_key, tool_request
from shop_tools import new_test_db


def test_key_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    path = tmp_path / "glm_api.txt"
    path.write_text("API Key ID: identifier\nAPI Key: identifier.secret", encoding="utf-8-sig")
    assert read_glm_key(path) == "identifier.secret"


def test_glm_transport_and_cache():
    def server(request):
        assert str(request.url) == GLM_URL
        assert request.headers["authorization"] == "Bearer test"
        body = json.loads(request.content)
        assert body["model"] == GLM_MODEL and body["thinking"]["type"] == "disabled"
        message = {"role": "assistant", "content": "Оплачен, 10%."}
        if body["messages"][-1]["role"] == "user":
            message = tool_request("get_order", order_id="A-102").message
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": {
            "prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 500}}})

    client = LiveClient("test", GLM_URL, GLM_MODEL, transport=httpx.MockTransport(server))
    with closing(new_test_db()) as db:
        trace = run_turn("Заказ A-102", Session("boris.kovalev@example.com"), db, client)["trace"]
    assert trace["cost_usd"] == 0.00016
    assert trace["calls"][0]["cost_usd"] == 0.00008


def test_partial_and_zero():
    assert price_call(1000, 0, None)["pricing"] == "upper_bound"
    assert price_call(1000, 0, None)["cost_usd"] == 0.00007
    assert price_call(1000, 0, 1000)["cost_usd"] == 0.00001
    row = dict(model_id=GLM_MODEL, provider="z.ai", passed=False, calls=[price_call(100, 1, 0)])
    assert cost_summary([row])["cost_per_success_usd"] is None
    row["calls"].append(price_call(None, None, None))
    assert cost_summary([row])["total_cost_usd"] is None
    assert cost_summary([{**row, "provider": "course"}])["pricing"] == "unpriced"


def test_failed_attempts_and_comparison(tmp_path):
    folders = [tmp_path / "baseline", tmp_path / "candidate"]
    for folder, passed in zip(folders, (60, 50)):
        folder.mkdir()
        hashes = {k: "abc" for k in ("eval/cases.v1.jsonl", "scoring.py", "data/shop.sql",
                                     "data/rules.md", "data/courses.md")}
        meta = dict(provider="z.ai", model=GLM_MODEL, tariff=TARIFF, sha256=hashes,
                    run_id=folder.name, commit=None, profile=folder.name)
        (folder / "metadata.json").write_text(json.dumps(meta))
        with (folder / "results.jsonl").open("w") as file:
            for i in range(60):
                row = dict(case_id=str(i // 3), repeat=i % 3 + 1, mode="live", model_id=GLM_MODEL,
                           run_id=folder.name, provider="z.ai", passed=i < passed, calls=[price_call(1000, 0, 0)])
                file.write(json.dumps(row) + "\n")
    result = compare(*folders)
    assert result["delta_pct"] == 20 and result["status"] == "alert"
    assert result["candidate"]["cost_per_success_usd"] == pytest.approx(0.0042 / 50)
    assert compare(*folders, billed=[0.06, 0.05])["delta_pct"] == 0
