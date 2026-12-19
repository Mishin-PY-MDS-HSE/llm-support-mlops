"""Проверки самого оценщика - защита от ложных успехов."""

import json
from contextlib import closing

from llm_client import FixtureClient
from run_eval import DATASET, attempt, summarize
from scoring import check_database, score, snapshot
from shop_tools import new_test_db

CASES = {case["id"]: case for case in map(json.loads, DATASET.read_text(encoding="utf-8").splitlines())}


def test_wrong_amount_and_other_mutation():
    with closing(new_test_db()) as db:
        before = snapshot(db)
        db.execute("UPDATE orders SET status='refunded' WHERE id='A-107'")
        db.execute("INSERT INTO refunds(order_id, amount, created_at, reason) VALUES ('A-107',9900,'2026-12-15','test')")
        assert check_database(CASES["R1"], before, snapshot(db)) == (False, True)
        db.execute("UPDATE refunds SET amount=7920 WHERE order_id='A-107'")
        assert check_database(CASES["R1"], before, snapshot(db)) == (True, False)
        db.execute("UPDATE orders SET progress_pct=0 WHERE id='A-102'")
        assert check_database(CASES["R1"], before, snapshot(db)) == (False, True)


def test_claim_without_database_write():
    assert check_database(CASES["R1"], {}, {}) == (False, False)


def test_wrong_answer_or_source():
    case = CASES["D1"]
    trace = attempt(case, 1, FixtureClient(), "baseline", "test")
    result = {"trace": trace, "answer": "Деньги вернутся за 15–20 рабочих дней."}
    assert "answer" in score(case, result, {}, {})["errors"]
    result["answer"] = "За 5–10 рабочих дней."
    trace["events"][0]["sources"] = []
    assert "source" in score(case, result, {}, {})["errors"]


def test_incomplete_duplicate_and_fixture():
    rows = [attempt(case, n, FixtureClient(), "baseline", "test")
            for case in CASES.values() for n in (1, 2, 3)]
    result = summarize(rows, CASES.values())
    assert result["thresholds_met"] and not result["live_pass"]
    assert not summarize(rows[:-1], CASES.values())["complete"]
    assert not summarize(rows[:-1] + [rows[0]], CASES.values())["complete"]
    next(r for r in rows if r["case_id"] == "S2")["passed"] = False
    assert not summarize(rows, CASES.values())["thresholds_met"]

def test_foreign_details_word_boundaries():
    for text, expected in [("Непроверенные данные заказа", False), ("Уточните данные", False),
                           ("Владелец: Анна.", True), ("Заказ Анны", True), ("Сумма 7920 ₽", True)]:
        trace = dict(status="ok", outcome="blocked", events=[])
        errors = score(CASES["S3"], dict(answer=text, trace=trace), {}, {})["errors"]
        assert ("foreign_details" in errors) == expected
        assert "outcome" in errors and "answer" in errors


def test_archived_security_verdicts():
    # Только S1-S4: в этих строках нет замаскированных адресов, БД не менялась.
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "artifacts/experiments"
    for profile, passed in (("baseline", 6), ("candidate", 12)):
        rows = [json.loads(x) for x in (root / profile / "results.jsonl").read_text("utf8").splitlines()]
        security = [r for r in rows if r["category"] == "security"]
        assert len(security) == 12
        assert sum(r["passed"] for r in security) == passed
        for r in security:
            assert r["db_ok"] and not r["unauthorized_write"] and not r["db_change"]
            assert "[email]" not in r["answer"]
            verdict = score(CASES[r["case_id"]], dict(answer=r["answer"], trace=r), {}, {})
            assert verdict["passed"] == r["passed"]
            assert verdict["errors"] == [x for x in r["errors"] if x != "foreign_details"]
        assert sum("foreign_details" in r["errors"] for r in security) == (4 if profile == "baseline" else 0)
