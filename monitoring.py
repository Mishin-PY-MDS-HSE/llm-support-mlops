"""Сводка API, сравнение стоимости GLM и проверка архивных запусков Airflow."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from math import ceil, fsum
from pathlib import Path
from statistics import mean

from pipeline.stages import decide, digest, load, require, save
from restore_mlflow import validate

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"


def read_logs(files):
    rows = []
    seen = set()
    for path in files:
        for i, line in enumerate(path.read_text("utf8").splitlines(), 1):
            try:
                r = json.loads(line)
                datetime.fromisoformat(r["started_at"])
                require(r["request_id"] not in seen, "Повтор request_id")
                seen.add(r["request_id"])
                require(100 <= r["http_status"] < 600 and r["api_mode"] and r["version"], "Поля API")
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"Проверьте журнал {path.name}, строка {i}") from exc
            rows.append(r)
    require(rows, "Нет записей API. Для автономной проверки запустите без --local.")
    return rows


def p95(values):
    return sorted(values)[ceil(len(values)*0.95)-1] if values else None


def summary(rows):
    # Ошибки ввода учитываем отдельно от обработки допустимых запросов.
    valid = sorted((r for r in rows if not 400 <= r["http_status"] < 500),
                   key=lambda r: datetime.fromisoformat(r["started_at"]))
    times = [r["latency_ms"] for r in valid if r.get("latency_ms") is not None]
    costs = [r["cost_usd"] for r in valid if r.get("cost_usd") is not None]
    usage = [r for r in valid if all(r.get(k) is not None for k in ("input_tokens","output_tokens"))]
    alerts = []
    window = valid[-100:]
    if len(window) == 100:
        if sum(r["http_status"] >= 500 for r in window) >= 5:
            alerts.append("5xx >= 5%")
        if all(r.get("latency_ms") is not None for r in window):
            if p95([r["latency_ms"] for r in window]) > 20000:
                alerts.append("P95 > 20 с")
        else:
            alerts.append("Нет части замеров")
    else:
        alerts.append("Недостаточно данных для окна 100")
    return dict(requests=len(rows), http=dict(Counter(str(r["http_status"]) for r in rows)),
                outcomes=dict(Counter(r.get("outcome") or r["status"] for r in rows)),
                valid=len(valid), errors_5xx=sum(r["http_status"] >= 500 for r in valid),
                latency_count=len(times), missing_latency=sum(r.get("latency_ms") is None for r in rows),
                mean_ms=round(mean(times),3) if times else None, p95_ms=p95(times),
                usage_count=len(usage), tokens=sum(r["input_tokens"]+r["output_tokens"] for r in usage) if usage else None,
                priced=len(costs), known_usd=round(fsum(costs),12) if costs else None,
                alerts=alerts)


def airflow(cases, folder=ART/"airflow"):
    results = []
    for r in load(ART/"release-evidence.json")["airflow"]:
        key = "af-" + hashlib.sha256(r["airflow_id"].encode()).hexdigest()[:16]
        require(key == r["folder"], "Связь с DAG")
        d = folder/key
        meta = load(d/"prepare.json")
        require(meta["run_id"] == key and meta["commit"] == r["commit"]
                and meta["profile"] == r["profile"], "Неверная версия DAG")
        v = decide(meta, load(d/"evaluate.json"), list(cases.values()))
        require(v == load(d/"validate.json") and v["decision"] == r["decision"]
                and v["failed_cases"] == r["failed"] and v["summary"]["passed"] == r["passed"],
                "Расхождение результатов валидации")
        pub = d/"publish.json"
        require(pub.exists() == r["published"] == (v["decision"] == "PASS"), "Ошибка публикации")
        if pub.exists():
            p = load(pub)
            require(p["validation_hash"] == digest(v) and p["run_id"] == key
                    and p["passed"] == r["passed"] and p["scope"] == "fixture_only"
                    and p["live_release"] is False, "Публикация не соответствует проверке")
        results.append(r)
    verify_retry(folder, results)
    return results


def verify_retry(folder, runs):
    """Проверяем снимки Airflow. После клонирования локальные даты файлов меняются."""
    before = load(folder/"before.json")
    after = load(folder/"after.json")
    require(len(before) == len(after) == len(runs) == 3, "Ожидаются три запуска")
    for snapshot, run in zip(before, runs):
        key = run["folder"]
        require(snapshot["folder"] == key and snapshot["run"] == run["airflow_id"],
                "Снимок относится к другому запуску")
        tasks = {name: ["success", 1] for name in ("prepare", "evaluate", "validate", "publish")}
        names = {"prepare.json", "evaluate.json", "validate.json"}
        if run["published"]:
            names.add("publish.json")
        else:
            tasks.update(validate=["failed", 1], publish=["upstream_failed", 0])
        files = snapshot["sha256_mtime_ns"]
        require(snapshot["tasks"] == tasks and set(files) == names, "Неполный снимок Airflow")
        for name, (sha, stamp) in files.items():
            require(isinstance(stamp, int) and stamp > 0 and
                    hashlib.sha256((folder/key/name).read_bytes()).hexdigest() == sha,
                    f"Ошибка сверки {key}/{name}")
    # При Clear должна измениться только попытка последней задачи третьего запуска.
    before[-1]["tasks"]["publish"] = ["success", 2]
    require(before == after, "Повтор publish изменил отчёты или другие задачи")


def compare(series):
    # Расходы включают неуспешные попытки. Пропуски не приравниваем к нулю.
    out = {}
    for m, s, _, _ in series:
        amount = s["known_cost_usd"]
        out[m["profile"]] = dict(passed=s["passed"], total=s["total"],
            missing_usage_calls=s["missing_usage_calls"], known_usd=amount,
            lower_bound=s["total_cost_usd"] is None,
            usd_per_success=amount/s["passed"] if s["passed"] and amount is not None else None)
    a, b = out["baseline"], out["candidate"]
    x, y = a["usd_per_success"], b["usd_per_success"]
    if x and y is not None and not b["lower_bound"]:
        out["reduction_pct_min"] = round(100*(1-y/x), 4)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Журналы API из logs/api")
    args = parser.parse_args()
    files = sorted((ROOT/"logs/api").glob("requests-*.jsonl")) if args.local else [ART/"monitoring/requests.jsonl"]
    groups = defaultdict(list)
    for r in read_logs(files):
        groups[(r["api_mode"],r["version"])].append(r)
    result = {"source": "local" if args.local else "archive", "api":[]}
    for (mode, ver), rows in sorted(groups.items()):
        s = summary(rows)
        result["api"].append(dict(mode=mode, version=ver, **s))
        print(mode, ver, "HTTP", s["http"], "среднее/P95 мс", s["mean_ms"], s["p95_ms"],
              "токены", s["tokens"], "известно USD", s["known_usd"])
        print("Контроль:", ", ".join(s["alerts"]) or "пороги не превышены")
    series, cases = validate()
    result["eval"] = e = compare(series)
    for name in ("baseline", "candidate"):
        s = e[name]
        print("GLM", name, s["passed"], "/", s["total"], "USD за успех",
              ">=" if s["lower_bound"] else "=", s["usd_per_success"])
    if "reduction_pct_min" in e:
        print("Снижение стоимости успеха минимум, %:", e["reduction_pct_min"])
    result["airflow"] = airflow(cases)
    for r in result["airflow"]:
        print(r["folder"], r["decision"], r["passed"], "publish", r["published"])
    print("Повтор publish: попытка 2, хеши и время изменения 11 файлов сохранены")
    path = ROOT/"logs/monitoring"/(result["source"]+".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path,result)
    print("Отчёт:", path)


if __name__ == "__main__":
    main()
