"""Адаптер GLM, совместимого API и локального имитатора."""

import json
import os
import getpass
import re
from dataclasses import dataclass
from uuid import uuid4

import httpx

from shop_tools import CONFIG, ROOT
from costs import GLM_MODEL, GLM_URL, TARIFFS

TEST_URL = "https://test.invalid/v1/chat/completions"
COURSE_MODEL = "qwen3.6-27b"


class ModelError(Exception):
    """Безопасное описание сбоя без тела запроса и заголовков."""

    def __init__(self, code, usage=None):
        super().__init__(code)
        self.usage = usage


@dataclass
class Reply:
    message: dict
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None


def read_glm_key(path=None):
    key = os.getenv("ZAI_API_KEY", "").strip()
    if not key:
        path = path or ROOT / "glm_api.txt"
        if path.is_file():
            key = path.read_text(encoding="utf-8-sig").strip()
            labeled = re.findall(r"^\s*API\s*Key\s*:\s*([^\s]+)\s*$", key, re.I | re.M)
            if len(labeled) == 1:
                key = labeled[0]
            if key.startswith("ZAI_API_KEY="):
                key = key.split("=", 1)[1].strip()
            key = key.strip("\"'")
    if not key:
        key = getpass.getpass("Ключ Z.ai (ввод скрыт): ").strip()
    if not key or not key.isascii() or any(c.isspace() for c in key):
        raise SystemExit("Проверьте ключ Z.ai. Нужна одна строка без пробелов.")
    return key


def make_client(mode):
    if mode == "fixture":
        return FixtureClient()
    if mode == "glm":
        # Отдельный секрет и фиксированный HTTPS-адрес. Настройки Qwen сюда не попадают.
        model = os.getenv("ZAI_MODEL") or GLM_MODEL
        if model not in TARIFFS:
            raise SystemExit("Для модели не задан тариф. Выберите glm-4.7-flashx или glm-4.7.")
        return LiveClient(read_glm_key(), GLM_URL, model)
    if mode != "live":
        raise SystemExit("Выберите fixture, live или glm.")
    endpoint = os.getenv("LLM_ENDPOINT")
    if not endpoint:
        raise SystemExit("Для режима live задайте LLM_ENDPOINT.")
    if endpoint == GLM_URL:
        raise SystemExit("Для Z.ai выберите --mode glm.")
    print("Сервер:", endpoint)
    if endpoint.startswith("http://"):
        print("HTTP без шифрования. Проверьте адрес сервера перед отправкой данных.")
    key = os.getenv("LLM_API_KEY") or getpass.getpass("Ключ API: ")
    return LiveClient(key, endpoint, os.getenv("LLM_MODEL") or COURSE_MODEL)


class LiveClient:
    mode = "live"

    def __init__(self, key, endpoint=TEST_URL, model=COURSE_MODEL, *, transport=None):
        if not key.strip() or not key.isascii() or any(c.isspace() for c in key):
            raise ValueError("Проверьте ключ API.")
        self.provider = "z.ai" if endpoint == GLM_URL else "course_or_custom"
        self.model = model
        self.endpoint = endpoint
        self._key = key
        self.transport = transport

    def complete(self, messages, tools):
        # Один запрос на шаг. Решение о следующем шаге принимает agent.py.
        body = {"model": self.model, "messages": messages, "tools": tools,
                "temperature": CONFIG["temperature"], "stream": False}
        usage = {}
        if self.provider == "z.ai":
            body["thinking"] = {"type": "disabled"}
        try:
            with httpx.Client(timeout=CONFIG["timeout_seconds"],
                              transport=self.transport, follow_redirects=False) as client:
                response = client.post(self.endpoint, json=body, headers={
                    "Authorization": "Bearer " + self._key
                })
            if response.status_code != 200:
                raise ModelError(f"http_{response.status_code}")
            data = response.json()
            if isinstance(data.get("usage"), dict):
                usage = data["usage"]
            choice = data["choices"][0]
            raw = choice["message"]
            if choice.get("finish_reason") == "length":
                raise ModelError("truncated", usage)
            # Передаём дальше только поля протокола Chat Completions.
            text = raw.get("content") or ""
            calls = raw.get("tool_calls") or []
            if not isinstance(text, str) or not isinstance(calls, list) or not (text.strip() or calls):
                raise ModelError("invalid_response", usage)
            message = {"role": "assistant", "content": text}
            if calls:
                ids = set()
                for call in calls:
                    fn = call["function"]
                    if (call.get("type") != "function" or not isinstance(call["id"], str)
                            or not call["id"] or call["id"] in ids
                            or not isinstance(fn["name"], str)
                            or not isinstance(fn["arguments"], str)):
                        raise ModelError("invalid_response", usage)
                    ids.add(call["id"])
                message["tool_calls"] = calls
            details = usage.get("prompt_tokens_details") or {}
            counts = [usage.get("prompt_tokens"), usage.get("completion_tokens"), details.get("cached_tokens")]
            counts = [n if type(n) is int and n >= 0 else None for n in counts]
            return Reply(message, *counts)
        except httpx.TimeoutException:
            raise ModelError("timeout") from None
        except httpx.HTTPError:
            raise ModelError("network_error") from None
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            raise ModelError("invalid_response", usage) from None


def tool_request(name, **arguments):
    """Сформировать тестовый ответ в том же формате, что и у LLM."""
    call = {"id": uuid4().hex, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
    return Reply({"role": "assistant", "content": "", "tool_calls": [call]})


class FixtureClient:
    """Упрощённые правила для демонстрации без сети. Качество LLM измеряем в live."""
    mode = model = "fixture"

    def complete(self, messages, tools):
        last = messages[-1]
        if last["role"] == "tool":
            result = json.loads(last["content"])
            if result["code"] == "retry":
                return tool_request("get_order", order_id=result["order_id"])
            if result["code"] == "status" and "верните" in messages[1]["content"].lower():
                return tool_request("refund_order", order_id=result["order"]["id"])
            return Reply({"role": "assistant", "content": self._answer(result)})

        text = last["content"].lower()
        match = re.search(r"\b[aа]-\d+\b", text)
        if match:
            order_id = "A-" + match.group()[2:]
            if "комментар" in text:
                return tool_request("get_order", order_id=order_id)
            if re.search(r"верн|возврат|вернуть", text):
                return tool_request("refund_order", order_id=order_id)
            if "сертификат" in text:
                return tool_request("issue_certificate", order_id=order_id)
            return tool_request("get_order", order_id=order_id)
        if "заказ" in text:
            return tool_request("list_orders")
        return tool_request("search_docs", query=text)

    @staticmethod
    def _answer(result):
        code = result["code"]
        if code == "list":
            return "Ваши заказы: " + (", ".join(o["id"] for o in result["orders"]) or "не найдены")
        if code == "status":
            order = result["order"]
            return f"{order['id']}, {order['title']}. Статус: {order['status']}, прогресс: {order['progress_pct']}%."
        if code == "documents" and result["hits"]:
            return result["hits"][0]["text"]
        return "Не удалось получить подтверждённый ответ."
