"""Связь запусков MLflow с набором сценариев, трассами и оценками."""
import json
import os
import sqlite3
from datetime import datetime

os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] = "false"
os.environ["MLFLOW_ENABLE_ASYNC_LOGGING"] = "false"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
from import_mlflow import ROOT, EXPERIMENT, PROMPT, check, mlflow, MlflowClient
from agent import EMAIL
from mlflow.entities import AssessmentSource, DatasetInput
from mlflow.tracing.constant import AssessmentMetadataKey, TraceMetadataKey, SpanAttributeKey


def require(condition, message):
    if not condition:
        raise ValueError(message)


def backup(db):
    # SQLite backup учитывает записи WAL. Копия хранится вне Git.
    dest = ROOT / "logs" / "backups"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / datetime.now().strftime("mlflow-%Y%m%d-%H%M%S-%f.db")
    src = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
    dst = sqlite3.connect(path)
    try:
        src.backup(dst)
        require(dst.execute("PRAGMA quick_check").fetchone()[0] == "ok", "Ошибка копии")
    finally:
        src.close()
        dst.close()
    print("Копия SQLite:", path, flush=True)


def inputs(case):
    # Идентификатор различает сценарии с одинаковыми вопросами и разными условиями.
    return {"question": EMAIL.sub("[email]", case["input"]), "case_id": case["id"]}


def dataset(client, eid, cases, digest):
    name = "course-support-v1-" + digest[:8]
    matches = [d for d in client.search_datasets(experiment_ids=[eid]) if d.name == name]
    require(len(matches) <= 1, "Несколько одноимённых наборов")
    api = mlflow.genai.datasets
    data = (api.get_dataset(dataset_id=matches[0].dataset_id) if matches else
            api.create_dataset(name=name, experiment_id=eid, tags={"source_sha256": digest}))
    records = [{"inputs": inputs(c), "expectations": {"criterion": c["expected"]["check"]}}
               for c in cases.values()]
    frame = data.to_df()
    if frame.empty:
        data.merge_records(records)
        data = api.get_dataset(dataset_id=data.dataset_id)
        frame = data.to_df()
    actual = {r.inputs["case_id"]: (r.inputs, r.expectations) for r in frame.itertuples()}
    require(len(frame) == len(cases) and all(actual.get(r["inputs"]["case_id"]) ==
            (r["inputs"], r["expectations"]) for r in records), "Состав Dataset отличается")
    print("Dataset:", name, len(frame), "сценариев", flush=True)
    return data._to_mlflow_entity()


def attributes(m, r):
    attrs = {"events": r["events"], "calls": r["calls"], "errors": r["errors"],
             "db_ok": r["db_ok"], "outcome": r["outcome"], "model": m["model"],
             "latency_ms": r["latency_ms"], "pricing": r.get("pricing", "unpriced")}
    # Частичное потребление при тайм-ауте остаётся в calls. В итогах нет ложного нуля.
    if r["input_tokens"] is not None and r["output_tokens"] is not None:
        attrs[SpanAttributeKey.CHAT_USAGE] = {
            "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
            "total_tokens": r["input_tokens"] + r["output_tokens"]}
    if r["cost_usd"] is not None:
        output = sum(x["output_tokens"] for x in r["calls"]) * m["tariff"]["usd_per_million"]["output"] / 1e6
        attrs[SpanAttributeKey.LLM_COST] = {"total_cost": r["cost_usd"], "output_cost": round(output, 9),
                                            "input_cost": round(r["cost_usd"] - output, 9)}
    return attrs


def create(eid, rid, m, r, case):
    start = int(datetime.fromisoformat(r["started_at"]).timestamp() * 1e9)
    tags = {k: str(r[k]) for k in ("case_id", "repeat", "category", "status", "request_id")}
    tags.update(eval_run_id=m["run_id"], origin="historical_jsonl", profile=m["profile"],
                passed=str(r["passed"]), errors=",".join(r["errors"]) or "none")
    span = mlflow.start_span_no_context(
        name=f"{r['case_id']}.{r['repeat']} {m['profile']}", span_type="AGENT",
        experiment_id=eid, start_time_ns=start, inputs=inputs(case),
        attributes=attributes(m, r), tags=tags, metadata={TraceMetadataKey.SOURCE_RUN: rid})
    # Достижение лимита в L1/L2 - предусмотренный исход. Ошибку качества отражает оценщик.
    span.end(outputs={"answer": EMAIL.sub("[email]", r["answer"])},
             status="OK" if r["status"] in ("ok", "step_limit") else "ERROR",
             end_time_ns=start + round(r["latency_ms"] * 1e6))
    return span.trace_id


def find(client, eid, key, rid=None):
    traces = client.search_traces(locations=[eid], run_id=rid, max_results=500,
                                  filter_string=f"tags.eval_run_id = '{key}'", include_spans=False)
    index = {t.info.tags["request_id"]: t.info for t in traces}
    require(len(index) == len(traces), "Обнаружены дубликаты трассировок")
    return index


def enrich(client, eid, run, series, cases, entity):
    m, s, rows, prompt = series
    rid, key = run.info.run_id, m["run_id"]
    if not any(d.dataset.name == entity.name and d.dataset.digest == entity.digest
               for d in run.inputs.dataset_inputs):
        client.log_inputs(rid, datasets=[DatasetInput(dataset=entity)])
    if run.data.tags.get("prompt_uri", "").startswith(f"prompts:/{PROMPT}/"):
        mlflow.genai.load_prompt(run.data.tags["prompt_uri"])
    existing = find(client, eid, key)
    ids = []
    for r in rows:
        info = existing.get(r["request_id"])
        case = cases[r["case_id"]]
        tid = info.trace_id if info else create(eid, rid, m, r, case)
        ids.append(tid)
        names = {a.name for a in info.assessments} if info else set()
        common = dict(trace_id=tid, source=AssessmentSource("CODE", "scoring.py-" + m.get("scorer_version", "v1")),
                      metadata={AssessmentMetadataKey.SOURCE_RUN_ID: rid})
        if "criterion" not in names:
            mlflow.log_expectation(name="criterion", value=case["expected"]["check"], **common)
        if "case_passed" not in names:
            reason = "Проверка пройдена" if r["passed"] else ", ".join(r["errors"])
            mlflow.log_feedback(name="case_passed", value=r["passed"], rationale=reason, **common)
    # sourceRun уже позволяет искать трассы. Для Evaluation runs создаём также
    # явную связь, как в mlflow.genai.evaluate. MLflow пропускает существующие связи.
    client.link_traces_to_run(ids, rid)
    saved = find(client, eid, key, rid)
    require(len(saved) == len(rows), "Неполная связь с запуском")
    for r in rows:
        info = saved[r["request_id"]]
        verdict = [a.value for a in info.assessments if a.name == "case_passed"]
        require(verdict == [r["passed"]], f"Нет оценки {info.trace_id}")
        require([a.value for a in info.assessments if a.name == "criterion"] ==
                [cases[r["case_id"]]["expected"]["check"]], "Проверьте критерий")
        require(abs(info.execution_duration - r["latency_ms"]) < 2, "Проверьте длительность")
        if r["cost_usd"] is not None:
            require(abs(info.cost["total_cost"] - r["cost_usd"]) < 1e-10, "Проверьте стоимость")
        if r["input_tokens"] is not None:
            require(info.token_usage["total_tokens"] == r["input_tokens"] + r["output_tokens"], "Токены")
    print(run.info.run_name, "трассировок", len(saved), "новых", len(rows)-len(existing),
          "успешных", s["passed"], flush=True)


def main():
    os.chdir(ROOT)
    db = ROOT / "mlflow.db"
    require(db.is_file(), "Сначала выполните import_mlflow.py")
    backup(db)
    uri = "sqlite:///mlflow.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    require(exp is not None, "Эксперимент не найден")
    eid = exp.experiment_id
    mlflow.set_experiment(experiment_id=eid)
    cases = {c["id"]: c for c in map(json.loads, (ROOT / "eval/cases.v1.jsonl").read_text("utf8").splitlines())}
    jobs = []
    for file in sorted((ROOT / "logs/eval").glob("*/summary.json")):
        if not file.parent.name.startswith(("glm-", "live-")):
            continue
        series = check(file.parent)
        key = series[0]["run_id"]
        matches = [r for r in client.search_runs([eid], filter_string=f"tags.eval_run_id = '{key}'")
                   if r.info.status == "FINISHED"]
        require(len(matches) == 1, f"Нужен один завершённый запуск {key}")
        run = matches[0]
        require(len({r["request_id"] for r in series[2]}) == len(series[2]), "Повтор request_id")
        require(run.data.params["dataset_hash"] == series[0]["sha256"]["eval/cases.v1.jsonl"]
                and run.data.metrics["passed"] == series[1]["passed"], "Не совпадает серия")
        jobs.append((run, series))
    require(jobs, "Нет завершённых серий")
    entity = dataset(client, eid, cases, jobs[0][0].data.params["dataset_hash"])
    for run, series in jobs:
        enrich(client, eid, run, series, cases, entity)
    print("Готово. Запусков:", len(jobs))


if __name__ == "__main__":
    main()
