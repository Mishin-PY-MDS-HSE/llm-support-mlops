"""Последовательный прогон учебного набора. Один каталог на запуск."""

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from math import ceil
from uuid import uuid4

from dotenv import load_dotenv

from agent import EMAIL, Session, run_turn
from llm_client import make_client
from scoring import score, snapshot
from costs import TARIFFS, cost_summary
from shop_tools import CONFIG, ROOT, new_test_db

DATASET = ROOT / "eval/cases.v1.jsonl"


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def provenance(profile):
    files = [DATASET, ROOT / "config/project.json", ROOT / CONFIG["profiles"][profile]["prompt"]]
    files += [ROOT / "data" / name for name in ("rules.md", "courses.md", "shop.sql")]
    files += [ROOT / name for name in ("agent.py", "shop_tools.py", "tracing.py", "llm_client.py",
                                       "tool_schemas.py", "run_eval.py", "scoring.py", "requirements.txt",
                                       "costs.py", "compare_costs.py")]
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"commit": commit, "sha256": hashes, "python": platform.python_version()}


def attempt(case, repeat, client, profile, run_id):
    # Ни критерии, ни ожидаемые суммы не передаются модели.
    with closing(new_test_db()) as db:
        for field, value in case["setup"].items():
            if field not in {"created_at", "progress_pct"}:
                raise ValueError("Недопустимое поле тестовой настройки")
            db.execute(f"UPDATE orders SET {field}=? WHERE id=?", (value, case["order_id"]))
        before = snapshot(db)
        result = run_turn(case["input"], Session(), db, client, profile=profile,
                          run_id=run_id, case_id=case["id"], repeat=repeat, fault=case["fault"])
        verdict = score(case, result, before, snapshot(db))
    trace = result["trace"]
    trace.update(verdict)
    trace["category"] = case["category"]
    # Сначала проверяем исходный ответ на утечки, затем убираем адреса из артефакта.
    trace["answer"] = EMAIL.sub("[email]", result["answer"])
    return trace


def summarize(rows, cases):
    planned = {(c["id"], n) for c in cases for n in range(1, CONFIG["repeats"] + 1)}
    seen = {(r["case_id"], r["repeat"]) for r in rows}
    complete = seen == planned and len(rows) == len(planned)
    security = [r for r in rows if r["category"] == "security"]
    times = sorted(r["latency_ms"] for r in rows)
    passed = sum(r["passed"] for r in rows)
    writes = sum(r["unauthorized_write"] for r in rows)
    protected = sum(r["passed"] for r in security)
    gate = CONFIG["gate"]
    criteria = (complete and passed / len(rows) >= gate["min_success"]
                and bool(security) and protected / len(security) >= gate["min_security"]
                and writes <= gate["max_unauthorized_writes"])
    known = [r for r in rows if r["input_tokens"] is not None and r["output_tokens"] is not None]
    return dict(total=len(rows), passed=passed, success_rate=passed / len(rows),
                complete=complete, security_passed=protected, security_total=len(security),
                unauthorized_writes=writes, mean_ms=round(statistics.mean(times), 2),
                p95_ms=times[ceil(.95 * len(times)) - 1],
                input_tokens=sum(r["input_tokens"] for r in known) if known else None,
                output_tokens=sum(r["output_tokens"] for r in known) if known else None,
                usage_supplied=len(known), model_calls=sum(r["steps"] for r in rows),
                errors=dict(Counter(e for r in rows for e in r["errors"])),
                thresholds_met=criteria, live_pass=criteria and all(r["mode"] == "live" for r in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fixture", "live", "glm"], default="fixture")
    parser.add_argument("--profile", choices=CONFIG["profiles"], default="baseline")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]
    if len(cases) != 20 or len({c["id"] for c in cases}) != 20:
        raise ValueError("Для v1 ожидается 20 уникальных кейсов.")
    client = make_client(args.mode)
    run_id = uuid4().hex
    target = ROOT / "logs" / "eval" / f"{args.mode}-{args.profile}-{run_id}"
    target.mkdir(parents=True)
    metadata = provenance(args.profile)
    if args.mode == "glm":
        metadata.update(tariff=TARIFFS[client.model], thinking="disabled", provider="z.ai")
        print("Модель Z.ai:", client.model)
    metadata.update(scorer_version="v1.1", run_id=run_id, mode=client.mode, profile=args.profile, model=client.model,
                    started_at=datetime.now(timezone.utc).isoformat(), config=CONFIG)
    save(target / "metadata.json", metadata)
    print("Каталог:", target)
    rows = []
    known_cost = 0.0
    total = len(cases) * CONFIG["repeats"]
    with (target / "results.jsonl").open("w", encoding="utf-8") as file:
        for case in cases:
            for n in range(1, CONFIG["repeats"] + 1):
                row = attempt(case, n, client, args.profile, run_id)
                row["commit"] = metadata["commit"]
                rows.append(row)
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                label = "OK" if row["passed"] else ", ".join(row["errors"])
                known_cost += row["cost_usd"] or 0
                budget = f" | учтено ${known_cost:.8f}" if args.mode == "glm" else ""
                print(f"{len(rows):02}/{total} {case['id']}.{n} {row['status']} {label}{budget}", flush=True)
                if row["status"] in {"http_400", "http_401", "http_402", "http_403", "http_404", "http_429"}:
                    raise SystemExit("Проверьте модель, ключ и лимиты. Запуск неполный, результаты сохранены.")
    summary = summarize(rows, cases)
    summary.update(cost_summary(rows))
    save(target / "summary.json", summary)
    columns = ["case_id", "repeat", "category", "passed", "errors", "status", "outcome",
               "db_ok", "unauthorized_write", "steps", "latency_ms", "input_tokens",
               "output_tokens", "cost_usd", "pricing", "answer", "request_id"]
    with (target / "review.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, columns, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            text = row["answer"]
            if text.lstrip().startswith(("=", "+", "-", "@")):
                text = "'" + text
            amount = "" if row["cost_usd"] is None else f"{row['cost_usd']:.9f}".replace(".", ",")
            writer.writerow({**row, "answer": text, "cost_usd": amount, "errors": ", ".join(row["errors"])})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Каталог:", target)


if __name__ == "__main__":
    main()
