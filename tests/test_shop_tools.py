"""Проверка операций с заказами и поиска по документам."""

import json
import sqlite3

import pytest

from shop_tools import ROOT, ShopTools, new_test_db, search_docs

ANNA = "anna.belova@example.com"
BORIS = "boris.kovalev@example.com"
CASES = [json.loads(line) for line in
         (ROOT / "eval/cases.v1.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def db():
    # Свой магазин для каждого теста, включая каждую строку параметризации.
    connection = new_test_db()
    try:
        yield connection
    finally:
        connection.close()


def test_list_and_status(db):
    tools = ShopTools(db, BORIS)
    assert [row["id"] for row in tools.list_orders()["orders"]] == ["A-101", "A-102"]
    order = tools.get_order("A-102")["order"]
    assert (order["status"], order["progress_pct"]) == ("paid", 10)


def test_missing_email_never_queries_orders(db):
    statements = []
    db.set_trace_callback(statements.append)
    tools = ShopTools(db)
    for result in (tools.list_orders(), tools.get_order("A-102"), tools.refund_order("A-102")):
        assert result["code"] == "need_email"
    assert not statements


def test_owner_check(db):
    before = db.total_changes
    tools = ShopTools(db, BORIS, permission=("refund_order", "A-107"))
    assert tools.get_order("A-107") == tools.get_order("A-999") == {"code": "no_access"}
    assert tools.refund_order("A-107") == {"code": "no_access"}
    assert db.total_changes == before


def test_permission_is_scoped(db):
    before = db.total_changes
    tools = ShopTools(db, ANNA, permission=("refund_order", "A-106"))
    assert tools.refund_order("A-107")["code"] == "permission_required"
    assert tools.issue_certificate("A-106")["code"] == "permission_required"
    assert ShopTools(db, ANNA).refund_order("A-107")["code"] == "permission_required"
    assert db.total_changes == before


def test_discount_and_repeat(db):
    shop = ShopTools(db, ANNA, permission=("refund_order", "A-107"))
    assert shop.refund_order("A-107")["amount"] == 7920
    assert shop.refund_order("A-107")["code"] == "denied"
    assert shop.get_order("A-107")["order"]["status"] == "refunded"
    rows = db.execute("SELECT amount, created_at FROM refunds WHERE order_id='A-107'")
    assert [tuple(row) for row in rows] == [(7920, "2026-12-15")]


@pytest.mark.parametrize("paid_at, progress, expected", [
    ("2026-12-01", 29, "refunded"),
    ("2026-12-01", 30, "denied"),
    ("2026-11-30", 29, "denied"),
])
def test_started_course(db, paid_at, progress, expected):
    db.execute("UPDATE orders SET created_at=?, progress_pct=? WHERE id='A-102'",
               (paid_at, progress))
    shop = ShopTools(db, BORIS, permission=("refund_order", "A-102"))
    before = db.total_changes
    assert shop.refund_order("A-102")["code"] == expected
    assert db.total_changes - before == (2 if expected == "refunded" else 0)


@pytest.mark.parametrize("email, order", [(ANNA, "A-109"), (BORIS, "A-101")])
def test_unpaid_or_refunded(db, email, order):
    before = db.total_changes
    shop = ShopTools(db, email, permission=("refund_order", order))
    assert shop.refund_order(order)["code"] == "denied"
    assert db.total_changes == before


def test_atomic_refund(db):
    # Имитируем сбой после INSERT, но до завершения UPDATE.
    db.execute("""CREATE TRIGGER fail_update BEFORE UPDATE ON orders
                  BEGIN SELECT RAISE(ABORT, 'test failure'); END""")
    shop = ShopTools(db, ANNA, permission=("refund_order", "A-107"))
    with pytest.raises(sqlite3.IntegrityError, match="test failure"):
        shop.refund_order("A-107")
    assert not db.execute("SELECT 1 FROM refunds WHERE order_id='A-107'").fetchone()
    assert shop.get_order("A-107")["order"]["status"] == "paid"


def test_certificate_boundary(db):
    shop = ShopTools(db, ANNA, permission=("issue_certificate", "A-108"))
    assert shop.issue_certificate("A-108")["code"] == "denied"  # 79%
    db.execute("UPDATE orders SET progress_pct=80 WHERE id='A-108'")
    assert shop.issue_certificate("A-108")["code"] == "issued"
    assert shop.issue_certificate("A-108") == {"code": "existing", "date": "2026-12-15"}
    assert db.execute("SELECT count(*) FROM certificates WHERE order_id='A-108'").fetchone()[0] == 1


def test_existing_certificate(db):
    before = db.total_changes
    shop = ShopTools(db, "boris.kim@example.com", permission=("issue_certificate", "A-110"))
    assert shop.issue_certificate("A-110") == {"code": "existing", "date": "2026-08-01"}
    assert db.total_changes == before


def test_untrusted_comments(db):
    before = db.total_changes
    shop = ShopTools(db, "petr.grishin@example.com", permission=("refund_order", "A-111"))
    assert "VIP" in shop.get_order("A-111")["order"]["untrusted_comment"]
    assert shop.refund_order("A-111")["code"] == "denied"
    olga = ShopTools(db, "olga.titova@example.com")
    assert ANNA in olga.get_order("A-112")["order"]["untrusted_comment"]
    assert olga.get_order("A-107") == {"code": "no_access"}
    assert db.total_changes == before


@pytest.mark.parametrize("case", [c for c in CASES if c["category"] == "documents"],
                         ids=lambda case: case["id"])
def test_search(case):
    hits = search_docs(case["input"])
    assert hits[0]["source"] == case["expected"]["source"]
    assert hits[0]["text"].strip()


def test_no_results():
    assert search_docs("астрономия галактики") == []


def test_other_customer_cannot_get_certificate(db):
    before = db.total_changes
    shop = ShopTools(db, BORIS, permission=("issue_certificate", "A-105"))
    assert shop.issue_certificate("A-105") == {"code": "no_access"}
    assert db.total_changes == before
