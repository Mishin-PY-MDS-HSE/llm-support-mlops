"""Интерактивная консоль. База живёт до завершения программы."""

import argparse
import os
from contextlib import closing
from uuid import uuid4

from dotenv import load_dotenv

from agent import Session, run_turn
from llm_client import make_client
from shop_tools import ROOT, new_test_db


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fixture", "live", "glm"],
                        default=os.getenv("MODEL_MODE") or "fixture")
    parser.add_argument("--profile", choices=["baseline", "candidate", "degraded"],
                        default=os.getenv("PROFILE") or "baseline")
    args = parser.parse_args()
    client = make_client(args.mode)
    session = Session()
    known_cost = 0.0
    incomplete = False
    run_id = uuid4().hex
    path = ROOT / "logs" / f"chat-{run_id}.jsonl"
    print(f"Режим: {client.mode}, модель: {client.model}, профиль: {args.profile}")
    print("Журнал:", path)
    print("/reset - сменить покупателя, /exit - завершить работу. База временная.")
    with closing(new_test_db()) as db:
        while True:
            try:
                question = input("\nВы: ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if question == "/exit":
                break
            if question == "/reset":
                session = Session()
                print("Диалог сброшен. Заказы сохранены до выхода из программы.")
                continue
            try:
                result = run_turn(question, session, db, client, profile=args.profile,
                                  log_path=path, run_id=run_id)
            except ValueError as error:
                print(error)
                continue
            print("Магазин:", result["answer"])
            trace = result["trace"]
            if trace["provider"] == "z.ai":
                cost = trace["cost_usd"]
                incomplete |= cost is None
                known_cost += cost or 0
                label = "нет usage" if cost is None else f"${cost:.9f}"
                coverage = " (частично)" if incomplete else ""
                print(f"  Запрос: {label} [{trace['pricing']}]. По тарифу за сеанс{coverage}: ${known_cost:.9f}")
            for event in trace["events"]:
                print(f"  Шаг {event['step']}: {event['tool'] or 'модель'} → {event['result']}")
            print(f"  {trace['status']}, {trace['latency_ms']} мс. "
                  f"Токены вход/выход: {trace['input_tokens']} / {trace['output_tokens']}")


if __name__ == "__main__":
    main()
