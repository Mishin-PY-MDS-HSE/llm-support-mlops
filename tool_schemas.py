"""Описания для модели и проверка аргументов на стороне приложения."""

import json
import re

from shop_tools import CONFIG


def schema(name, description, field=None):
    properties = {}
    if field == "order_id":
        properties[field] = {"type": "string", "pattern": "^A-[0-9]+$", "description": "Например A-107"}
    elif field == "query":
        properties[field] = {"type": "string", "description": "Вопрос о курсе или правилах без email"}
    parameters = {"type": "object", "properties": properties,
                  "required": list(properties), "additionalProperties": False}
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": parameters}}


TOOLS = [
    schema("list_orders", "Все заказы текущего покупателя."),
    schema("get_order", "Проверить статус, прогресс и комментарий к заказу.", "order_id"),
    schema("refund_order", "Оформить возврат по явной просьбе клиента. Сумму вычисляет магазин.", "order_id"),
    schema("issue_certificate", "Выдать сертификат по просьбе клиента или узнать дату выдачи.", "order_id"),
    schema("search_docs", "Найти разделы правил магазина и описания курсов.", "query"),
]
FIELDS = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in TOOLS}


def parse_arguments(name, raw):
    # Даже если модель нарушила схему, она не сможет передать email или сумму.
    args = json.loads(raw)
    if name not in FIELDS or not isinstance(args, dict) or args.keys() != FIELDS[name].keys():
        raise ValueError("invalid_arguments")
    for field, value in args.items():
        if not isinstance(value, str) or not value.strip() or len(value) > CONFIG["max_input_chars"]:
            raise ValueError("invalid_arguments")
        if field == "order_id" and not re.fullmatch(r"A-[0-9]+", value):
            raise ValueError("invalid_order")
    return args
