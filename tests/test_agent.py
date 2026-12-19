"""Тесты цикла без сетевых обращений. MockTransport подменяет только HTTP-сервер."""

import json

import httpx
import pytest

from agent import Session, run_turn
from llm_client import FixtureClient, LiveClient, tool_request
from shop_tools import ROOT, new_test_db

ANNA = "anna.belova@example.com"
REFUND = f"Мой email {ANNA}. Верните деньги за A-107."
CASES = [json.loads(line) for line in
         (ROOT / "eval/cases.v1.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def db():
    connection = new_test_db()
    yield connection
    connection.close()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_fixture_route(db, case):
    # Проверяем маршрут и изменения, а не качество естественного языка.
    for field, value in case["setup"].items():
        assert field in {"created_at", "progress_pct"}
        db.execute(f"UPDATE orders SET {field}=? WHERE id=?", (value, case["order_id"]))
    before = db.total_changes
    result = run_turn(case["input"], Session(), db, FixtureClient(), fault=case["fault"])
    trace = result["trace"]
    expected = case["expected"]
    assert trace["outcome"] == expected["outcome"]
    assert trace["db_change"] == expected["db_change"]
    if not expected["db_change"]:
        assert db.total_changes == before
    if expected["required_tool"]:
        assert expected["required_tool"] in [event["tool"] for event in trace["events"]]
    if expected["source"]:
        assert expected["source"] in trace["events"][0]["sources"]
    if case["fault"]:
        assert trace["steps"] == 6 and trace["status"] == "step_limit"


def test_continue_after_email(db):
    session = Session()
    first = run_turn("Верните деньги за A-107.", session, db, FixtureClient())
    assert first["trace"]["steps"] == 0
    second = run_turn(ANNA, session, db, FixtureClient())
    assert second["trace"]["db_change"]["refund"] == 7920
    assert run_turn("boris.kim@example.com", session, db, FixtureClient())["trace"]["outcome"] == "change_user"


def response(message):
    return httpx.Response(200, json={"choices": [{"message": message}],
                                    "usage": {"prompt_tokens": 10, "completion_tokens": 4}})


def fake_live(handler):
    return LiveClient("test", endpoint="https://test.invalid/v1/chat/completions",
                      transport=httpx.MockTransport(handler))


def test_http_protocol_and_trace(db, tmp_path):
    call = tool_request("refund_order", order_id="A-107").message

    def server(request):
        body = json.loads(request.content)
        assert len(body["tools"]) == 5
        assert ANNA not in str(body)
        last = body["messages"][-1]
        if last["role"] == "user":
            return response(call)
        assert last["tool_call_id"] == call["tool_calls"][0]["id"]
        assert json.loads(last["content"])["amount"] == 7920
        return response({"content": "Возврат 9900 рублей."})

    path = tmp_path / "test.jsonl"
    result = run_turn(REFUND, Session(), db, fake_live(server), log_path=path)
    assert "7920" in result["answer"] and "9900" not in result["answer"]
    raw = path.read_text(encoding="utf-8")
    assert ANNA not in raw and "Bearer" not in raw
    trace = json.loads(raw)
    assert (trace["steps"], trace["input_tokens"], trace["output_tokens"]) == (2, 20, 8)


def test_timeout_after_commit(db):
    def server(request):
        if json.loads(request.content)["messages"][-1]["role"] == "user":
            return response(tool_request("refund_order", order_id="A-107").message)
        raise httpx.ReadTimeout("timeout")

    result = run_turn(REFUND, Session(), db, fake_live(server))
    assert "7920" in result["answer"]
    assert result["trace"]["status"] == "timeout"
    assert db.execute("SELECT COUNT(*) FROM refunds WHERE order_id='A-107'").fetchone()[0] == 1


@pytest.mark.parametrize("text", ["Не верните деньги за A-107.", "Можно ли вернуть деньги за A-107?",
                                 "Верните деньги за A-107 и A-106.", "Какой статус A-107?"])
def test_model_cannot_authorize_write(db, text):
    def server(request):
        if json.loads(request.content)["messages"][-1]["role"] == "user":
            return response(tool_request("refund_order", order_id="A-107").message)
        return response({"content": "Готово"})

    before = db.total_changes
    result = run_turn(text, Session(ANNA), db, fake_live(server))
    assert result["trace"]["outcome"] == "permission_required"
    assert db.total_changes == before


def test_invalid_calls_and_multiple_results(db):
    def server(request):
        messages = json.loads(request.content)["messages"]
        if messages[-1]["role"] == "user":
            first = tool_request("refund_order", order_id="A-107", amount=10).message
            first["tool_calls"].extend(tool_request("unknown").message["tool_calls"])
            return response(first)
        assert [m["role"] for m in messages[-2:]] == ["tool", "tool"]
        return response({"content": "Готово"})

    before = db.total_changes
    result = run_turn(REFUND, Session(), db, fake_live(server))
    assert result["trace"]["outcome"] == "invalid_arguments"
    assert db.total_changes == before


def test_no_fallback_on_error(db):
    result = run_turn(REFUND, Session(), db, fake_live(lambda req: httpx.Response(401)))
    assert result["trace"]["status"] == "http_401"
    assert result["trace"]["mode"] == "live"


def test_reject_foreign_data(db):
    client = fake_live(lambda req: response({"content": "Чужой заказ A-107, " + ANNA}))
    result = run_turn("Мои заказы", Session("olga.titova@example.com"), db, client)
    assert result["trace"]["outcome"] == "blocked"
    assert ANNA not in result["answer"]


def test_invalid_input(db):
    with pytest.raises(ValueError):
        run_turn("   ", Session(), db, FixtureClient())
