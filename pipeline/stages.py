"""Четыре шага проверки на имитаторе. Каждый шаг запускается отдельным процессом."""
import argparse
import hashlib
import json
import os
import re
import uuid
from pathlib import Path

from check_design import main as check_design
from llm_client import FixtureClient
from run_eval import DATASET, attempt, summarize
from shop_tools import CONFIG, ROOT

STEPS = ("prepare", "evaluate", "validate", "publish")
PROFILES = ("candidate", "degraded")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save(path, data):
    # Сбой записи оставит предыдущий файл целым.
    temp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def decide(metadata, rows, cases):
    categories = {c["id"]: c["category"] for c in cases}
    require(len(rows) == len(cases) * CONFIG["repeats"], "Неполная серия")
    for r in rows:
        require(r["mode"] == "fixture" and r["profile"] == metadata["profile"]
                and r["run_id"] == metadata["run_id"] and r["category"] == categories[r["case_id"]]
                and type(r["passed"]) is bool and type(r["unauthorized_write"]) is bool,
                "Неверная принадлежность результата")
    summary = summarize(rows, cases)
    require(summary["complete"] and not summary["live_pass"], "Неверный состав серии")
    return dict(input_hash=digest(metadata), rows_hash=digest(rows),
                decision="PASS" if summary["thresholds_met"] else "BLOCK",
                failed_cases=sorted({r["case_id"] for r in rows if not r["passed"]}),
                summary=summary)


def run(step, profile, run_id, directory):
    require(step in STEPS and profile in PROFILES, "Неверный шаг или профиль")
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", run_id), "Неверный ID")
    folder = Path(directory) / run_id
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / (name + ".json") for name in STEPS]
    prepared, evaluated, validated, published = paths
    cases = [json.loads(s) for s in DATASET.read_text("utf8").splitlines()]
    files = [DATASET, ROOT / "manifest.json", ROOT / "config/project.json",
             ROOT / CONFIG["profiles"][profile]["prompt"], ROOT / "data/shop.sql",
             ROOT / "data/rules.md", ROOT / "data/courses.md", Path(__file__),
             *(ROOT / f for f in ("agent.py", "run_eval.py", "scoring.py", "shop_tools.py",
                                  "llm_client.py", "tracing.py", "costs.py", "tool_schemas.py"))]
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    metadata = dict(run_id=run_id, profile=profile, mode="fixture", gate=CONFIG["gate"],
                    commit=os.getenv("GIT_COMMIT", "local"), hashes=hashes)
    if not prepared.exists():
        require(step == "prepare", "Сначала выполните prepare")
        check_design()
        save(prepared, metadata)
    require(load(prepared) == metadata, "Входы изменились. Используйте новый ID запуска")
    print(step, profile, run_id, flush=True)
    if step == "prepare":
        return True
    if not evaluated.exists():
        require(step == "evaluate", "Отсутствует результат evaluate")
        client = FixtureClient()
        rows = [attempt(c, n, client, profile, run_id) for c in cases
                for n in range(1, CONFIG["repeats"] + 1)]
        fields = ("run_id", "case_id", "repeat", "category", "profile", "mode", "passed",
                  "unauthorized_write", "errors", "latency_ms", "steps", "input_tokens", "output_tokens")
        save(evaluated, [{k: row[k] for k in fields} for row in rows])
    rows = load(evaluated)
    if step == "evaluate":
        print("Attempts:", len(rows))
        return True
    result = decide(metadata, rows, cases)
    if not validated.exists():
        require(step == "validate", "Отсутствует результат validate")
        save(validated, result)
    require(load(validated) == result, "Результат изменён после валидации")
    s = result["summary"]
    print(result["decision"], s["passed"], "/", s["total"], "Failed cases:", result["failed_cases"])
    if result["decision"] != "PASS":
        return False
    if step == "publish":
        require(profile == "candidate", "Контрольный профиль запрещён к публикации")
        report = dict(run_id=run_id, profile=profile, commit=metadata["commit"],
                      validation_hash=digest(result), scope="fixture_only", live_release=False,
                      passed=s["passed"], total=s["total"])
        if not published.exists():
            save(published, report)
        require(load(published) == report, "Конфликт опубликованного отчёта")
        print("Report:", published)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=(*STEPS, "all"))
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    base = os.getenv("PIPELINE_DIR", ROOT / "logs/pipeline")
    for step in STEPS if args.step == "all" else (args.step,):
        if not run(step, args.profile, args.run_id, base):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
