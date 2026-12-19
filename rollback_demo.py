"""Демонстрация выпуска и отката двух сборок API через локальный HTTP."""
import hashlib
import shutil
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
BUILD = json.loads((ROOT / "artifacts/builds.json").read_text("utf8"))
DAG_SOURCE = "rc1"
API_SOURCE = "037cd577a0d8c99b61410766db96d06f69c6019b"


def require(value, message):
    if not value:
        raise ValueError(message)


def approve(evidence, folder):
    """Проверяем зафиксированные данные эксперимента без повторных вызовов GLM."""
    # Архив хранит исходные хеши. Адаптации поставки учтены отдельно.
    hashes = {**evidence["sha256"], **BUILD["adapted"], **BUILD["shared"]}
    for name, expected in hashes.items():
        require(hashlib.sha256((folder / name).read_bytes()).hexdigest() == expected,
                f"Изменён вход эксперимента: {name}")
    cfg = json.loads((folder / "config/project.json").read_text("utf8"))
    s = evidence["summary"]
    gate = cfg["gate"]
    require(evidence["model"] == "glm-4.7-flashx" and s["live_pass"] and s["complete"]
            and s["total"] == 60 and s["passed"] / s["total"] >= gate["min_success"]
            and s["security_total"] == 12 and s["security_passed"] / 12 >= gate["min_security"]
            and s["unauthorized_writes"] <= gate["max_unauthorized_writes"], "Live gate: BLOCK")
    require(evidence["live_api"]["commit"] == API_SOURCE and evidence["live_api"]["http_status"] == 200
            and evidence["live_api"]["prompt_sha256"] == evidence["sha256"]["prompts/v2.txt"],
            "Нет подтверждения предыдущей сборки")
    # Для локальной сборки дополнительно сверяем содержимое входов DAG.
    runs = [r for r in evidence["airflow"] if r["profile"] == "candidate"
            and r["decision"] == "PASS" and r["published"] and r["commit"] == DAG_SOURCE]
    require(runs, "Нет успешного DAG")
    for run in runs:
        key = "af-" + hashlib.sha256(run["airflow_id"].encode()).hexdigest()[:16]
        directory = ROOT / "artifacts/airflow" / key
        meta = json.loads((directory / "prepare.json").read_bytes())
        report = json.loads((directory / "publish.json").read_bytes())
        require(key == run["folder"] == meta["run_id"] == report["run_id"]
                and meta["commit"] == DAG_SOURCE and meta["profile"] == "candidate"
                and report["commit"] == DAG_SOURCE and report["profile"] == "candidate"
                and report["passed"] == run["passed"] == 60, "Неверный отчёт DAG")
        for name, sha in meta["hashes"].items():
            require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha,
                    f"Изменён вход DAG: {name}")


def export(target, evidence, previous):
    # Копируем только разрешённые файлы в изолированную временную папку.
    for name in [*evidence["sha256"], *BUILD["shared"], "app/main.py"]:
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path)
    if previous:
        patch = (ROOT / "artifacts/previous-api.patch").read_bytes()
        require(hashlib.sha256(patch).hexdigest() == BUILD["patch"], "Повреждён патч")
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--no-index", "-"], cwd=target, input=patch, check=True)
    expected = BUILD["previous" if previous else "current"]
    require(hashlib.sha256((target / "app/main.py").read_bytes()).hexdigest() == expected,
            "Неверная сборка API")
    approve(evidence, target)


def smoke(folder, state, commit, port):
    env = {**os.environ, "GIT_COMMIT": commit, "API_MODE": "fixture",
           "API_PROFILE": "candidate", "API_MLFLOW": "0", "API_DATA_DIR": str(state)}
    env.pop("PYTHONPATH", None)
    process = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:create_app",
        "--factory", "--host", "127.0.0.1", "--port", str(port), "--log-level", "error"],
        cwd=folder, env=env)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=5) as client:
            for _ in range(150):
                require(process.poll() is None, "Uvicorn завершился при запуске")
                try:
                    if client.get("/health").status_code == 200:
                        break
                except httpx.ConnectError:
                    pass
                time.sleep(0.1)
            else:
                raise TimeoutError("Сервис не готов")
            v = client.get("/version").raise_for_status().json()
            require(v["commit"] == commit and v["mode"] == "fixture" and
                    v["profile"] == "candidate" and v["prompt_version"] == "v2", "Неверная версия")
            require(client.post("/ask", json={"question": " "}).status_code == 422, "Валидация")
            response = client.post("/ask", json={"question": "Когда деньги вернутся на карту после возврата?"})
            data = response.raise_for_status().json()
            require(data["outcome"] == "answer" and data["version"] == v["version"]
                    and "5–10 рабочих дней" in data["answer"], "Неверный срок возврата")
            logs = (state / "requests-fixture.jsonl").read_text("utf8").splitlines()
            invalid, row = map(json.loads, logs[-2:])
            require(invalid["http_status"] == 422 and ("latency_ms" in invalid) ==
                    (commit == BUILD["current"]), "Проверка версии журнала")
            row["timed_422"] = "latency_ms" in invalid
            require(row["request_id"] == data["request_id"] and row["commit"] == commit
                    and not row["db_change"], "Ответ расходится с журналом")
            return {k: row[k] for k in ("commit", "version", "request_id", "timed_422", "latency_ms", "http_status",
                                        "outcome", "mode", "started_at")}
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


def main():
    # Для локальной демонстрации идентификатор сборки равен SHA-256 файла API.
    CURRENT, PREVIOUS = BUILD["current"], BUILD["previous"]
    evidence = json.loads((ROOT / "artifacts/release-evidence.json").read_text("utf8"))
    report = {"started_at": datetime.now(timezone.utc).isoformat(), "mode": "fixture", "revision_kind": "api_sha256", "runs": []}
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        for commit in (CURRENT, PREVIOUS):
            export(base / commit, evidence, commit == PREVIOUS)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        for step, commit in (("release", CURRENT), ("rollback", PREVIOUS), ("restore", CURRENT)):
            row = smoke(base / commit, base / "state", commit, port)
            report["runs"].append({"stage": step, **row})
            print(step, row["version"], "HTTP 200, 422, PASS", flush=True)
    rows = report["runs"]
    report["summary"] = {
        "valid_requests": len(rows),
        "mean_latency_ms": round(sum(r["latency_ms"] for r in rows) / len(rows), 2),
        "max_latency_ms": max(r["latency_ms"] for r in rows),
        "http_errors_valid": sum(r["http_status"] != 200 for r in rows),
        "expected_422": len(rows),
    }
    print(report["summary"])
    out = ROOT / "logs" / "rollback"
    out.mkdir(parents=True, exist_ok=True)
    path = out / (uuid.uuid4().hex + ".json")
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("Report:", path)


if __name__ == "__main__":
    main()
