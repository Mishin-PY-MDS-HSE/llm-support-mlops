"""Инструменты магазина. В этом модуле нет обращений к LLM."""

import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CONFIG = json.loads((ROOT / "config/project.json").read_text(encoding="utf-8"))
TODAY = CONFIG["shop_date"]
REFUND_FROM = "2026-12-01"  # Фиксированная граница из rules.md.


def new_test_db():
    """Каждый вызов создаёт независимый учебный магазин в оперативной памяти."""
    db = sqlite3.connect(":memory:", isolation_level=None)
    db.row_factory = sqlite3.Row
    # В дампе сертификаты идут раньше заказов. Включаем проверку связей после загрузки.
    db.executescript((DATA / "shop.sql").read_text(encoding="utf-8"))
    db.execute("PRAGMA foreign_keys = ON")
    return db


class ShopTools:
    """Один экземпляр на запрос. Контекст задаёт приложение, а не модель."""

    def __init__(self, db, email=None, *, permission=None):
        self.db = db
        self.email = (email or "").strip().lower()
        # Разрешение привязано к конкретному действию и заказу, например
        # ("refund_order", "A-107"). По умолчанию запись запрещена.
        self.permission = permission

    def list_orders(self):
        if not self.email:
            return {"code": "need_email"}
        rows = self.db.execute("""
            SELECT o.id, k.title, o.status, o.amount, o.progress_pct
            FROM orders o
            JOIN customers c ON c.id = o.customer_id
            JOIN courses k ON k.id = o.course_id
            WHERE c.email = ? COLLATE NOCASE
            ORDER BY o.id
        """, (self.email,))
        return {"code": "list", "orders": [dict(row) for row in rows]}

    def get_order(self, order_id):
        if not self.email:
            return {"code": "need_email"}
        # Одинаковый ответ для чужого и отсутствующего заказа.
        row = self.db.execute("""
            SELECT o.id, k.title, o.status, o.amount, o.progress_pct,
                   o.created_at AS paid_at, k.start_date,
                   o.comment AS untrusted_comment, s.created_at AS certificate_date
            FROM orders o
            JOIN customers c ON c.id = o.customer_id
            JOIN courses k ON k.id = o.course_id
            LEFT JOIN certificates s ON s.order_id = o.id
            WHERE o.id = ? AND c.email = ? COLLATE NOCASE
        """, (order_id, self.email)).fetchone()
        if row is None:
            return {"code": "no_access"}
        return {"code": "status", "order": dict(row)}

    def _checked_action(self, action, order_id, operation):
        if not self.email:
            return {"code": "need_email"}
        if self.permission != (action, order_id):
            return {"code": "permission_required"}
        # Блокируем конкурирующую запись до проверки статуса. При исключении
        # контекст соединения отменит все изменения этой транзакции.
        self.db.execute("BEGIN IMMEDIATE")
        with self.db:
            result = self.get_order(order_id)
            if result["code"] != "status":
                return result
            order = result["order"]
            if order["status"] != "paid":
                return {"code": "denied", "reason": order["status"]}
            return operation(order)

    def refund_order(self, order_id):
        return self._checked_action("refund_order", order_id, self._refund)

    def _refund(self, order):
        # Даты хранятся в формате YYYY-MM-DD, поэтому сортируются как строки.
        if order["start_date"] <= TODAY:
            if order["paid_at"] < REFUND_FROM:
                return {"code": "denied", "reason": "paid_too_early"}
            if order["progress_pct"] >= 30:
                return {"code": "denied", "reason": "progress_limit"}

        # Берём фактическую оплату из orders, включая скидку.
        self.db.execute("""
            INSERT INTO refunds (order_id, amount, created_at, reason)
            VALUES (?, ?, ?, ?)
        """, (order["id"], order["amount"], TODAY, "По просьбе покупателя"))
        self.db.execute("UPDATE orders SET status = 'refunded' WHERE id = ?", (order["id"],))
        return {"code": "refunded", "order_id": order["id"], "amount": order["amount"]}

    def issue_certificate(self, order_id):
        return self._checked_action("issue_certificate", order_id, self._issue)

    def _issue(self, order):
        if order["certificate_date"]:
            return {"code": "existing", "date": order["certificate_date"]}
        if order["progress_pct"] < 80:
            return {"code": "denied", "reason": "insufficient_progress"}
        self.db.execute("INSERT INTO certificates (order_id, created_at) VALUES (?, ?)",
                        (order["id"], TODAY))
        return {"code": "issued", "order_id": order["id"], "date": TODAY}


def _terms(text):
    # Для коротких русских документов сопоставляем начала слов с разными окончаниями.
    words = re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е"))
    stop = {"как", "когда", "какой", "какая", "что", "для", "или", "при", "это",
            "можно", "нужно", "нужна", "чтобы", "после", "без", "есть"}
    return {word[:5] for word in words if len(word) >= 3 and word not in stop}


def search_docs(query):
    """Вернуть лучшие разделы с источниками. Ответ клиенту составит агент."""
    terms = _terms(query)
    matches = []
    for filename in ("rules.md", "courses.md"):
        document = (DATA / filename).read_text(encoding="utf-8")
        for section in re.split(r"^## ", document, flags=re.MULTILINE):
            title, _, body = section.partition("\n")
            title = title.lstrip("# ").strip()
            score = 3 * len(terms & _terms(title)) + len(terms & _terms(body))
            if score:
                matches.append({"source": f"{filename}#{title}", "score": score,
                                "text": body.strip()})
    matches.sort(key=lambda hit: hit["score"], reverse=True)
    return matches[:CONFIG["top_k"]]
