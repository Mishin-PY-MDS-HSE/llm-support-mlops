"""Проверка запущенного сервиса по HTTP. Команда --glm разрешает один платный вопрос."""
import argparse

import httpx


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def check(url, glm=False):
    with httpx.Client(base_url=url, timeout=210, trust_env=False) as client:
        require(client.get("/health").raise_for_status().json()["status"] == "ok", "Сервис не готов")
        version = client.get("/version").raise_for_status().json()
        print("Версия:", version)
        require(version["mode"] == ("glm" if glm else "fixture"), "Проверьте API_MODE и флаг --glm")
        invalid = client.post("/ask", json={"question": " "})
        require(invalid.status_code == 422, "Пустая строка должна давать 422")
        print("Пустой вопрос: 422")
        result = client.post("/ask", json={"question": "Когда деньги вернутся на карту после возврата?"})
        require(result.status_code == 200, f"Ошибка {result.status_code}: {result.text[:250]}")
        data = result.json()
        require(data["version"] == version["version"] and data["request_id"] and
                data["outcome"] == "answer" and data["answer"].strip(), "Проверьте ответ агента")
        print("Ответ:", data["answer"])
        print("OK, request_id =", data["request_id"])
        return data["request_id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--glm", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    check(f"http://127.0.0.1:{args.port}", args.glm)
