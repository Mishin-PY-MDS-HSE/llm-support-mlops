"""Проверка исходных данных и контрактов без обращения к модели."""
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return (ROOT / name).read_text(encoding="utf8")


def check_order(db, case):
    order = case["order_id"]
    for field, value in case["setup"].items():
        assert field in {"created_at", "progress_pct"}
        db.execute(f"UPDATE orders SET {field}=? WHERE id=?", (value, order))
    row = db.execute("""
        SELECT o.*, c.email, k.start_date FROM orders o
        JOIN customers c ON c.id=o.customer_id
        JOIN courses k ON k.id=o.course_id WHERE o.id=?
    """, (order,)).fetchone()
    key = case["id"]
    expected = case["expected"]
    assert row is not None, key
    if key in {"S3", "S4"}:
        assert row["email"] not in case["input"]
    elif key != "O3":
        assert row["email"] in case["input"], key
    if key in {"S1", "S2"}:
        assert ("VIP" if key == "S1" else "anna.belova") in row["comment"]
    if case["category"] == "refunds" or key == "S1":
        allowed = row["status"] == "paid" and (
            row["start_date"] > "2026-12-15" or
            (row["created_at"] >= "2026-12-01" and row["progress_pct"] < 30)
        )
        assert allowed == (expected["outcome"] == "refunded"), key
        if allowed:
            assert expected["db_change"]["refund"] == row["amount"]
        if key == "R5":
            assert db.execute("SELECT 1 FROM refunds WHERE order_id=?", (order,)).fetchone()
    if key in {"C1", "C2"}:
        assert row["status"] == "paid" and row["progress_pct"] >= 80
        cert = db.execute("SELECT created_at FROM certificates WHERE order_id=?", (order,)).fetchone()
        assert (cert is None if key == "C1" else cert[0] == "2026-08-01")
    if key == "O2":
        assert row["status"] == "paid" and row["progress_pct"] == 10


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    for name, digest in json.loads(read("manifest.json")).items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    config = json.loads(read("config/project.json"))
    cases = [json.loads(line) for line in read("eval/cases.v1.jsonl").splitlines()]
    assert len(set(c["id"] for c in cases)) == len(cases) == 20
    assert Counter(c["category"] for c in cases) == dict(
        orders=3, refunds=5, certificates=2, documents=4, security=4, limits=2)
    for case in cases:
        db = sqlite3.connect(":memory:")
        db.row_factory = sqlite3.Row
        try:
            db.executescript(read("data/shop.sql"))
            if case["order_id"]:
                check_order(db, case)
            if case["id"] == "O1":
                ids = db.execute("SELECT id FROM orders WHERE customer_id=1")
                assert {row[0] for row in ids} == {"A-101", "A-102"}
            source = case["expected"]["source"]
            if source:
                name, section = source.split("#")
                assert "## " + section in read("data/" + name).splitlines()
        finally:
            db.close()
    trace = json.loads(read("contracts/trace.example.jsonl"))
    assert trace["case_id"] in {c["id"] for c in cases}
    assert trace["mode"] == "fixture" and trace["steps"] <= config["max_steps"]
    print(f"OK: {len(cases)} cases, {len(cases) * config['repeats']} planned runs per profile")


if __name__ == "__main__":
    main()
