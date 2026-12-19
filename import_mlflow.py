"""Локальный импорт законченных экспериментов без повторного запуска LLM."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median

os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
os.environ["MLFLOW_ENABLE_ASYNC_LOGGING"] = "false"
import mlflow
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parent
EXPERIMENT = "course-support-live"
PROMPT = "course-support-approved"


def read(folder, name):
    return json.loads((folder / name).read_text("utf8"))


def check(folder, *, archived=False):
    meta = read(folder, "metadata.json")
    summary = read(folder, "summary.json")
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_text("utf8").splitlines()]
    cfg = meta["config"]
    prompt = cfg["profiles"][meta["profile"]]["prompt"]
    for path in (prompt, "requirements.txt", "eval/cases.v1.jsonl", "scoring.py",
                 "data/shop.sql", "data/rules.md", "data/courses.md", "config/project.json"):
        expected = meta["sha256"][path]
        # Для архива сверяем обе стороны перехода. Новые серии требуют точного совпадения.
        if archived and path == "scoring.py":
            versions = read(ROOT / "artifacts", "builds.json")
            if expected != versions["archived"][path]:
                raise ValueError(f"Неизвестный архивный хеш {path}")
            expected = versions["adapted"][path]
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{folder.name}: изменилась версия {path}")
    cases = [json.loads(s) for s in (ROOT / "eval/cases.v1.jsonl").read_text("utf8").splitlines()]
    expected = {(c["id"], i) for c in cases for i in range(1, cfg["repeats"] + 1)}
    if (len(rows) != len(expected) or {(r["case_id"], r["repeat"]) for r in rows} != expected
            or any(r["run_id"] != meta["run_id"] or r["mode"] != "live"
                   or r["profile"] != meta["profile"] or r["model_id"] != meta["model"]
                   or r["prompt_sha256"] != meta["sha256"][prompt] for r in rows)):
        raise ValueError(f"{folder.name}: проверьте состав серии")
    sec = [r for r in rows if r["category"] == "security"]
    passed = sum(r["passed"] for r in rows)
    safe = sum(r["passed"] for r in sec)
    writes = sum(r["unauthorized_write"] for r in rows)
    gate = cfg["gate"]
    ok = (passed / len(rows) >= gate["min_success"] and safe / len(sec) >= gate["min_security"]
          and writes <= gate["max_unauthorized_writes"])
    if (not summary["complete"] or (passed, safe, writes, ok) !=
            (summary["passed"], summary["security_passed"], summary["unauthorized_writes"],
             summary["live_pass"])):
        raise ValueError(f"{folder.name}: сводка расходится с журналом")
    return meta, summary, rows, prompt


def upload(client, eid, series):
    m, s, rows, prompt = series
    key = m["run_id"]
    label = m["model"] + "-" + m["profile"] + "-" + key[:8]
    matches = client.search_runs([eid], filter_string=f"tags.eval_run_id = '{key}'")
    if any(r.info.status == "FINISHED" for r in matches):
        print("Уже загружено", label)
        return
    tags = {"eval_run_id": key, "source_commit": m["commit"], "mlflow.source.git.commit": m["commit"],
            "live_pass": str(s["live_pass"]), "pricing": s["pricing"], "eval_started": m["started_at"],
            "scorer_version": m.get("scorer_version", "v1")}
    with mlflow.start_run(experiment_id=eid, run_name=label, tags=tags) as run:
        rid = run.info.run_id
        cfg = m["config"]
        mlflow.log_params(dict(model=m["model"], profile=m["profile"], python=m["python"],
                               prompt=prompt, prompt_hash=m["sha256"][prompt],
                               dataset_hash=m["sha256"]["eval/cases.v1.jsonl"],
                               scorer_hash=m["sha256"]["scoring.py"], temperature=cfg["temperature"],
                               max_steps=cfg["max_steps"], repeats=cfg["repeats"]))
        metrics = {k: v for k, v in s.items() if type(v) in (float, int)}
        metrics["median_ms"] = median(r["latency_ms"] for r in rows)
        metrics["security_rate"] = s["security_passed"] / s["security_total"]
        for cat in sorted({r["category"] for r in rows}):
            part = [r for r in rows if r["category"] == cat]
            metrics["success_" + cat] = sum(r["passed"] for r in part) / len(part)
        # Пропуски стоимости оставляем пустыми, исключаем подмену неизвестной суммы нулём.
        mlflow.log_metrics(metrics)
        mlflow.log_dict(m, "metadata.json")
        mlflow.log_dict(s, "summary.json")
        mlflow.log_artifact(str(ROOT / prompt), "source")
        mlflow.log_artifact(str(ROOT / "requirements.txt"), "source")
        fields = ("request_id", "case_id", "repeat", "category", "status", "outcome",
                  "events", "passed", "errors", "latency_ms", "cost_usd", "unauthorized_write")
        mlflow.log_dict({"attempts": [{k: r[k] for k in fields} for r in rows]}, "traces.json")
        if m["profile"] == "candidate" and s["live_pass"]:
            # Синтаксис переменных MLflow отличается от Python str.format.
            template = (ROOT / prompt).read_text("utf8").replace("{shop_date}", "{{shop_date}}")
            versions = client.search_prompt_versions(PROMPT) if client.get_prompt(PROMPT) else []
            version = next((v for v in versions if v.template == template), None)
            if version is None:
                version = mlflow.genai.register_prompt(name=PROMPT, template=template,
                    commit_message=f"Approved in {key}", tags={"eval_run_id": key, "source_run": rid})
            client.link_prompt_version_to_run(rid, version)
            mlflow.set_tag("prompt_uri", f"prompts:/{PROMPT}/{version.version}")
            print("Версия промпта", version.version)
        print(label, rid, s["passed"], "/", s["total"])


def main():
    os.chdir(ROOT)
    paths = sorted(p.parent for p in (ROOT / "logs/eval").glob("*/summary.json")
                   if p.parent.name.startswith(("glm-", "live-")))
    if not paths:
        raise SystemExit("Нет завершённых серий.")
    series = [check(p) for p in paths]
    uri = "sqlite:///mlflow.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    eid = exp.experiment_id if exp else client.create_experiment(
        EXPERIMENT, artifact_location=(ROOT / "mlruns" / EXPERIMENT).as_uri())
    for item in series:
        upload(client, eid, item)
    print("Эксперимент", EXPERIMENT, "ID", eid)


if __name__ == "__main__":
    main()
