"""Журнал без email, ключей, комментариев покупателей и текстов диалога."""

import hashlib
import json
import os
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from shop_tools import CONFIG
from costs import TARIFFS, price_call


class Trace:
    def __init__(self, client, profile, prompt, run_id, case_id, repeat):
        self.start = perf_counter()
        self.data = dict(
            schema_version=1, request_id=uuid4().hex, run_id=run_id, case_id=case_id,
            repeat=repeat, profile=profile, mode=client.mode, model_id=client.model,
            commit=os.getenv("GIT_COMMIT"), eval_version=CONFIG["eval_version"],
            prompt_sha256=hashlib.sha256(prompt).hexdigest(),
            started_at=datetime.now(timezone.utc).isoformat(), steps=0, events=[],
            input_tokens=None, output_tokens=None, db_change={}, passed=None,
            unauthorized_write=None,
            provider=getattr(client, "provider", client.mode), calls=[], cost_usd=None,
        )

    def count(self, reply):
        self.add_call(reply.input_tokens, reply.output_tokens, reply.cached_tokens)

    def failed_call(self, usage):
        usage = usage or {}
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        self.add_call(usage.get("prompt_tokens"), usage.get("completion_tokens"), cached)

    def add_call(self, prompt, output, cached):
        if self.data["provider"] == "z.ai" and self.data["model_id"] in TARIFFS:
            call = price_call(prompt, output, cached, self.data["model_id"])
            self.data["tariff_date"] = TARIFFS[self.data["model_id"]]["date"]
        else:
            call = dict(input_tokens=prompt, output_tokens=output, cached_tokens=cached,
                        cost_usd=None, pricing="unpriced")
        self.data["calls"].append(call)
        # Если сервер пропустил usage хотя бы раз, итог по этому полю неизвестен.
        for key in ("input_tokens", "output_tokens"):
            n = call[key]
            if type(n) is not int or n < 0:
                n = None
            previous = 0 if self.data["steps"] == 1 else self.data[key]
            self.data[key] = None if n is None or previous is None else previous + n

    def event(self, tool, result, sources=()):
        self.data["events"].append(dict(step=self.data["steps"], tool=tool,
                                        result=result, sources=list(sources)))

    def finish(self, path, status, outcome):
        if self.data["provider"] == "z.ai" and self.data["model_id"] in TARIFFS:
            calls = self.data["calls"]
            if all(c["cost_usd"] is not None for c in calls):
                self.data["cost_usd"] = round(sum(c["cost_usd"] for c in calls), 9)
                self.data["pricing"] = "upper_bound" if any(c["pricing"] == "upper_bound" for c in calls) else "tariff"
            else:
                self.data["pricing"] = "incomplete"
        self.data.update(status=status, outcome=outcome,
                         latency_ms=round((perf_counter() - self.start) * 1000, 2))
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(self.data, ensure_ascii=False) + "\n")
        return self.data
