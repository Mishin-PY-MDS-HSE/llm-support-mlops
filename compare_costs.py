"""Сравнение двух серий GLM на одном наборе. Вход - каталоги или последние серии."""

import argparse
import json
from pathlib import Path
from math import isfinite

from costs import cost_summary
from shop_tools import ROOT


def latest(profile):
    paths = (ROOT / "logs/eval").glob(f"glm-{profile}-*/summary.json")
    path = max(paths, key=lambda x: x.stat().st_mtime_ns, default=None)
    if path is None:
        raise ValueError(f"Нет завершённой серии GLM для {profile}.")
    return path.parent


def load_run(folder):
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    pairs = {(row["case_id"], row["repeat"]) for row in rows}
    if (len(rows) != 60 or len(pairs) != 60 or meta.get("provider") != "z.ai"
            or any(r["run_id"] != meta["run_id"] or r["mode"] != "live" for r in rows)):
        raise ValueError("Нужны завершённые серии GLM с 60 уникальными попытками.")
    return meta, rows, pairs


def compare(first, second, billed=None, limit=10):
    left, right = load_run(first), load_run(second)
    a, b = left[0], right[0]
    if left[2] != right[2] or a["run_id"] == b["run_id"]:
        raise ValueError("Проверьте пары сценариев и номера запусков.")
    for name in ("eval/cases.v1.jsonl", "scoring.py", "data/shop.sql", "data/rules.md", "data/courses.md"):
        if a["sha256"][name] != b["sha256"][name]:
            raise ValueError("Изменились условия сравнения: " + name)
    if a["model"] != b["model"] or a["tariff"] != b["tariff"]:
        raise ValueError("Модель или тариф различаются.")
    if not isfinite(limit) or limit < 0:
        raise ValueError("Порог должен быть неотрицательным.")
    report = {"basis": "billing" if billed is not None else "tariff", "alert_threshold_pct": limit}
    for i, (meta, rows, _) in enumerate([left, right]):
        stats = cost_summary(rows)
        if billed is not None:
            total = billed[i]
            if not isfinite(total) or total < 0:
                raise ValueError("Суммы должны быть конечными и неотрицательными.")
            stats["billed_usd"] = total
        else:
            total = stats["total_cost_usd"]
        passed = sum(r["passed"] for r in rows)
        report[("baseline", "candidate")[i]] = dict(
            run_id=meta["run_id"], profile=meta["profile"], commit=meta["commit"],
            passed=passed, success_rate=passed / len(rows), **stats,
            comparison_usd_per_success=total / passed if passed and total is not None else None)
    old = report["baseline"]["comparison_usd_per_success"]
    new = report["candidate"]["comparison_usd_per_success"]
    report["delta_pct"] = None
    report["status"] = "insufficient_data"
    if old and new is not None:
        delta = round((new / old - 1) * 100, 4)
        report["delta_pct"] = delta
        report["status"] = "alert" if delta > limit else "ok"
        if billed is None and any(report[k]["pricing"] == "upper_bound" for k in ("baseline", "candidate")):
            report["status"] = "estimated_" + report["status"]
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--limit", type=float, default=10)
    parser.add_argument("--billed-usd", type=float, nargs=2, metavar=("BASELINE", "CANDIDATE"))
    args = parser.parse_args()
    try:
        first = args.baseline or latest("baseline")
        second = args.candidate or latest("candidate")
        report = compare(first, second, args.billed_usd, args.limit)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    path = second / f"comparison-{report['baseline']['run_id']}-{report['basis']}.json"
    text = json.dumps(report, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    print(text)
    print("Сохранено:", path)


if __name__ == "__main__":
    main()
