"""Восстановление двух архивных серий GLM в отдельном локальном MLflow."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "artifacts/experiments"
PROFILES = ("baseline", "candidate")


def validate(archive=ARCHIVE):
    """Проверяем обе серии до открытия базы, сохраняя исходные оценки ответов."""
    files = json.loads((archive / "manifest.json").read_text("utf8"))
    expected = {p + "/" + f for p in PROFILES
                for f in ("metadata.json", "summary.json", "results.jsonl")}
    if set(files) != expected:
        raise ValueError("Неполный перечень файлов")
    for name in sorted(expected):
        if hashlib.sha256((archive / name).read_bytes()).hexdigest() != files[name]:
            raise ValueError("Ошибка SHA-256: " + name)
    from import_mlflow import check
    from run_eval import summarize, cost_summary
    cases = [json.loads(x) for x in (ROOT / "eval/cases.v1.jsonl").read_text("utf8").splitlines()]
    series = []
    for profile in PROFILES:
        item = check(archive / profile, archived=True)
        meta, summary, rows, _ = item
        if (meta["profile"] != profile or meta["model"] != "glm-4.7-flashx"
                or len(rows) != 60 or len({r["request_id"] for r in rows}) != 60
                or any(r["commit"] != meta["commit"] for r in rows)
                or summary != {**summarize(rows, cases), **cost_summary(rows)}):
            raise ValueError("Не совпадают метаданные или метрики: " + profile)
        series.append(item)
    return series, {c["id"]: c for c in cases}


def main():
    os.chdir(ROOT)
    # Отдельная база и каталог артефактов. Рабочий mlflow.db не используется.
    os.environ.update(MLFLOW_DISABLE_TELEMETRY="true", MLFLOW_ENABLE_ASYNC_TRACE_LOGGING="false",
                      MLFLOW_TRACKING_URI="sqlite:///logs/replay/mlflow.db",
                      MLFLOW_REGISTRY_URI="sqlite:///logs/replay/mlflow.db")
    from enrich_mlflow import dataset, enrich, require
    from import_mlflow import EXPERIMENT, PROMPT, MlflowClient, mlflow, upload
    series, cases = validate()
    base = ROOT / "logs/replay"
    base.mkdir(parents=True, exist_ok=True)
    uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    eid = exp.experiment_id if exp else client.create_experiment(
        EXPERIMENT, artifact_location=(base / "artifacts").as_uri())
    mlflow.set_experiment(experiment_id=eid)
    entity = dataset(client, eid, cases, series[0][0]["sha256"]["eval/cases.v1.jsonl"])
    for item in series:
        m, s, rows, prompt = item
        upload(client, eid, item)
        matches = [r for r in client.search_runs([eid], filter_string=f"tags.eval_run_id = '{m['run_id']}'")
                   if r.info.status == "FINISHED"]
        require(len(matches) == 1, "Ожидался один завершённый запуск")
        run = matches[0]
        rid = run.info.run_id
        client.set_tag(rid, "original_mlflow_run_id", m["original_mlflow_run_id"])
        client.set_tag(rid, "origin", "historical_jsonl")
        require(all(run.data.metrics.get(k) == v for k, v in s.items() if type(v) in (float, int)),
                "Метрики MLflow отличаются от сохранённых")
        require({"metadata.json", "summary.json", "traces.json", "source"} <=
                {a.path for a in client.list_artifacts(rid)}, "Потеряны артефакты")
        if m["profile"] == "candidate":
            version = mlflow.genai.load_prompt(run.data.tags["prompt_uri"])
            require(version.name == PROMPT and version.template ==
                    (ROOT / prompt).read_text("utf8").replace("{shop_date}", "{{shop_date}}"),
                    "Неверная версия промпта")
        enrich(client, eid, run, item, cases, entity)
        print(m["profile"], rid, flush=True)
    print("OK: 2 runs, 120 traces, 20 cases, prompt verified")


if __name__ == "__main__":
    main()
