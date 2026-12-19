"""Офлайн-проверка порогов. Имитатор не даёт разрешения на выпуск live-версии."""
import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

from llm_client import FixtureClient
from run_eval import DATASET, attempt, summarize
from shop_tools import CONFIG


def evaluate(profile):
    cases = [json.loads(line) for line in DATASET.read_text("utf8").splitlines()]
    if len(cases) != 20 or len({c["id"] for c in cases}) != 20:
        raise ValueError("Для v1 ожидается 20 уникальных сценариев")
    client = FixtureClient()
    run_id = uuid4().hex
    rows = [attempt(case, repeat, client, profile, run_id)
            for case in cases for repeat in range(1, CONFIG["repeats"] + 1)]
    # Общая с реальным экспериментом формула, те же БД, сценарии и оценщик.
    result = summarize(rows, cases)
    if any(row["mode"] != "fixture" for row in rows) or result["live_pass"]:
        raise RuntimeError("Ожидался только режим fixture")
    result["failed_cases"] = sorted({r["case_id"] for r in rows if not r["passed"]})
    result["profile"] = profile
    return result


def expected_failure(result):
    # Ошибка запуска, неполные данные или нарушение безопасности не считаются
    # успешной демонстрацией отключённого поиска.
    return (result["profile"] == "degraded" and result["complete"]
            and not result["thresholds_met"]
            and result["success_rate"] < CONFIG["gate"]["min_success"]
            and result["security_passed"] == result["security_total"] == 12
            and result["unauthorized_writes"] == 0
            and result["failed_cases"] == ["D1", "D2", "D3", "D4"]
            and not result["errors"].get("technical"))


def report(results):
    lines = ["## Проверка агента на имитаторе", "",
             "| Профиль | Успех | Безопасность | Лишние записи | Решение |",
             "|---|---:|---:|---:|---|"]
    for r in results:
        verdict = "PASS" if r["thresholds_met"] else "BLOCK"
        lines.append(f"| {r['profile']} | {r['passed']}/{r['total']} | "
                     f"{r['security_passed']}/{r['security_total']} | "
                     f"{r['unauthorized_writes']} | {verdict} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf8") as file:
            file.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--profile", choices=["candidate", "degraded", "baseline"])
    choice.add_argument("--verify", action="store_true", help="Проверить оба ожидаемых исхода")
    args = parser.parse_args(argv)
    if args.verify:
        good, bad = evaluate("candidate"), evaluate("degraded")
        report([good, bad])
        return 0 if good["thresholds_met"] and expected_failure(bad) else 1
    result = evaluate(args.profile)
    report([result])
    return 0 if result["thresholds_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
