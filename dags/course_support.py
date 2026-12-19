"""Ручная проверка двух профилей. Для повторов сохраняем результаты по ID запуска."""
from datetime import datetime, timezone
import hashlib
import subprocess

from airflow.sdk import DAG, Param, get_current_context, task


@task(retries=0)
def execute_stage(stage):
    ctx = get_current_context()
    profile = ctx["params"]["profile"]
    # В имени папки нет двоеточий или косых черт из Airflow run_id.
    key = hashlib.sha256(ctx["run_id"].encode()).hexdigest()[:16]
    subprocess.run(["python", "-m", "pipeline.stages", stage, "--profile", profile,
                    "--run-id", "af-" + key], cwd="/opt/project", check=True)


with DAG(
    dag_id="course_support_quality", schedule=None, catchup=False, max_active_runs=1,
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    params={"profile": Param("candidate", type="string", enum=["candidate", "degraded"])},
    tags=["course-support", "fixture"],
) as dag:
    prepare, evaluate, validate, publish = [
        execute_stage.override(task_id=name)(name)
        for name in ("prepare", "evaluate", "validate", "publish")
    ]
    prepare >> evaluate >> validate >> publish
