"""Стоимость в USD. Внутренний расчёт в целых миллиардных долях доллара."""

GLM_MODEL = "glm-4.7-flashx"
GLM_URL = "https://api.z.ai/api/paas/v4/chat/completions"
TARIFF = {
    "model": GLM_MODEL, "date": "2026-12-14",
    "source": "https://docs.z.ai/guides/overview/pricing",
    "usd_per_million": {"input": 0.07, "cached": 0.01, "output": 0.40},
}
TARIFFS = {
    GLM_MODEL: TARIFF,
    "glm-4.7": {**TARIFF, "model": "glm-4.7",
                "usd_per_million": {"input": 0.60, "cached": 0.11, "output": 2.20}},
}


def price_call(prompt, output, cached, model=GLM_MODEL):
    call = dict(input_tokens=prompt, output_tokens=output, cached_tokens=cached,
                cost_usd=None, pricing="missing_usage")
    if any(type(n) is not int or n < 0 for n in (prompt, output)):
        return call
    if cached is not None and (type(cached) is not int or not 0 <= cached <= prompt):
        return call
    # Если сервер не показал долю кэша, считаем по полной ставке и помечаем оценку.
    hit = cached or 0
    rates = {k: round(v * 1000) for k, v in TARIFFS[model]["usd_per_million"].items()}
    nano = (prompt - hit) * rates["input"] + hit * rates["cached"] + output * rates["output"]
    call.update(cost_usd=nano / 10**9, pricing="upper_bound" if cached is None else "tariff")
    return call


def cost_summary(rows):
    if not rows or any(r.get("provider") != "z.ai" or r["model_id"] not in TARIFFS for r in rows):
        return {"pricing": "unpriced", "total_cost_usd": None, "cost_per_success_usd": None}
    calls = [call for r in rows for call in r["calls"]]
    unknown = sum(c["cost_usd"] is None for c in calls)
    estimated = sum(c["pricing"] == "upper_bound" for c in calls)
    known = round(sum(c["cost_usd"] or 0 for c in calls), 9)
    passed = sum(r["passed"] for r in rows)
    # В числителе также затраты на неуспешные попытки, включая повторы инструментов.
    status = "incomplete" if unknown else ("upper_bound" if estimated else "tariff")
    return dict(pricing=status, missing_usage_calls=unknown, unknown_cache_calls=estimated,
                known_cost_usd=known, total_cost_usd=None if unknown else known,
                cost_per_attempt_usd=None if unknown else round(known / len(rows), 12),
                cost_per_success_usd=None if unknown or not passed else round(known / passed, 12))
