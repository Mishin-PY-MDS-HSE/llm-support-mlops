"""Один запрос - одна сессия покупателя и отдельное соединение SQLite."""
import hashlib
import json
import logging
import os
import sqlite3
import subprocess
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import time_ns, perf_counter_ns
from uuid import uuid4

from dotenv import dotenv_values
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent import Session, run_turn
from costs import GLM_MODEL, GLM_URL
from llm_client import FixtureClient, LiveClient
from shop_tools import CONFIG, ROOT

logger = logging.getLogger("uvicorn.error")


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=CONFIG["max_input_chars"],
                          examples=["Когда деньги вернутся на карту после возврата?"])

    @field_validator("question")
    @classmethod
    def valid_text(cls, value):
        if not value.strip() or "\x00" in value:
            raise ValueError("Нужен непустой вопрос")
        value.encode("utf8")
        return value.strip()


class Answer(BaseModel):
    answer: str
    outcome: str
    version: str
    request_id: str
    mode: str


class Failure(BaseModel):
    detail: str
    request_id: str


def revision(settings):
    if settings.get("GIT_COMMIT"):
        return settings["GIT_COMMIT"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True, timeout=3).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def adapter(mode, cfg):
    if mode == "fixture":
        return FixtureClient()
    # В серверном процессе нельзя запрашивать ключ через интерактивный ввод.
    key = cfg.get("ZAI_API_KEY") or ""
    if not key:
        file = ROOT / "glm_api.txt"
        if not file.is_file():
            raise RuntimeError("Укажите ZAI_API_KEY или glm_api.txt")
        raw = file.read_text("utf-8-sig").strip()
        import re
        labeled = re.findall(r"^\s*API\s*Key\s*:\s*([^\s]+)\s*$", raw, re.I | re.M)
        key = (labeled[0] if len(labeled) == 1 else raw.removeprefix("ZAI_API_KEY=")).strip().strip("\"'")
        if not key:
            raise RuntimeError("Пустой ключ GLM")
    return LiveClient(key, endpoint=GLM_URL, model=GLM_MODEL)


def connect(path):
    # mode=rw не создаст новую пустую БД, если файл исчез после запуска.
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


def ready(path):
    try:
        with closing(connect(path)) as db:
            for table in ("orders", "courses", "customers", "refunds", "certificates"):
                db.execute(f"SELECT 1 FROM {table} LIMIT 1")
        return True
    except sqlite3.Error:
        return False


class TimedClient:
    """Интервалы вызовов модели для расчёта задержки."""
    def __init__(self, client):
        self.client = client
        self.model, self.mode = client.model, client.mode
        self.provider = getattr(client, "provider", self.mode)
        self.intervals = []

    def complete(self, messages, tools):
        start = time_ns()
        ok = False
        try:
            reply = self.client.complete(messages, tools)
            ok = True
            return reply
        finally:
            self.intervals.append((start, time_ns(), ok))


def create_app(*, directory=None, client=None, settings=None):
    cfg = {**dotenv_values(ROOT / ".env"), **os.environ} if settings is None else settings
    mode = cfg.get("API_MODE", "fixture")
    profile = cfg.get("API_PROFILE", "candidate")
    if mode not in ("fixture", "glm") or profile not in ("baseline", "candidate"):
        raise ValueError("API_MODE: fixture или glm. API_PROFILE: baseline или candidate.")
    folder = Path(directory or cfg.get("API_DATA_DIR") or ROOT / "logs" / "api").resolve()
    path = folder / f"shop-{mode}.db"
    prompt = ROOT / CONFIG["profiles"][profile]["prompt"]
    commit = revision(cfg)
    digest = hashlib.sha256(prompt.read_bytes()).hexdigest()
    version = f"{profile}-{commit[:8]}-{digest[:8]}"
    lock = Lock()

    @asynccontextmanager
    async def lifespan(app):
        if mode == "glm" and commit == "unknown":
            raise RuntimeError("Для GLM нужен Git или переменная GIT_COMMIT")
        app.state.client = client or adapter(mode, cfg)
        folder.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with closing(sqlite3.connect(path, isolation_level=None)) as db:
                db.executescript((ROOT / "data/shop.sql").read_text("utf8"))
        if not ready(path):
            raise RuntimeError("Рабочая база не готова. Проверьте API_DATA_DIR.")
        app.state.observer = None
        if cfg.get("API_MLFLOW") == "1":
            from app.observation import Observer
            app.state.observer = Observer(mode)
        yield

    app = FastAPI(title="Поддержка магазина онлайн-курсов", version="1.0", lifespan=lifespan)

    @app.middleware("http")
    async def start_timer(request: Request, call_next):
        # Валидация тела выполняется до входа в обработчик /ask.
        request.state.started_ns = perf_counter_ns()
        request.state.received = datetime.now(timezone.utc).isoformat()
        return await call_next(request)

    def error_timing(request):
        return dict(started_at=request.state.received,
                    latency_ms=round((perf_counter_ns() - request.state.started_ns) / 1e6, 3))

    def record(row):
        row.update(commit=commit, version=version, api_mode=mode)
        try:
            with lock, (folder / f"requests-{mode}.jsonl").open("a", encoding="utf8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            logger.error("Журнал недоступен. request_id=%s", row["request_id"])

    def failure(status, detail, row):
        row["http_status"] = status
        record(row)
        return JSONResponse(status_code=status, content={"detail": detail, "request_id": row["request_id"]})

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc):
        # Стандартный ответ FastAPI может повторять введённый email.
        return failure(422, "Передайте одно поле question со строкой от 1 до 2000 символов без пустых запросов.",
                       dict(request_id=uuid4().hex, status="invalid_input", steps=0,
                            **error_timing(request)))

    @app.get("/health", summary="Готовность базы и локальной конфигурации")
    def health():
        ok = ready(path) and prompt.is_file() and hashlib.sha256(prompt.read_bytes()).hexdigest() == digest
        return JSONResponse(status_code=200 if ok else 503, content={"status": "ok" if ok else "unavailable"})

    @app.get("/version", summary="Версия агента, модели и шаблона")
    def info():
        return dict(version=version, profile=profile, commit=commit, model=app.state.client.model,
                    mode=mode, prompt_version=prompt.stem, prompt_sha256=digest,
                    mlflow=app.state.observer is not None)

    @app.post("/ask", response_model=Answer, summary="Обработать одно обращение",
              responses={n: {"model": Failure} for n in (422, 502, 503, 504)})
    def ask(body: Question, request: Request):
        timed = TimedClient(app.state.client)
        start = time_ns()
        try:
            if hashlib.sha256(prompt.read_bytes()).hexdigest() != digest:
                raise OSError("prompt changed")
            with closing(connect(path)) as db:
                result = run_turn(body.question, Session(), db, timed, profile=profile)
        except (sqlite3.Error, OSError):
            return failure(503, "Магазин временно недоступен.",
                           dict(request_id=uuid4().hex, status="unavailable", steps=len(timed.intervals),
                                **error_timing(request)))
        end = time_ns()
        row = result["trace"]
        row["llm_ms"] = [round((b-a)/1e6, 3) for a, b, _ in timed.intervals]
        status = row["status"]
        # При подтверждённой записи сообщаем результат даже при сбое следующей генерации.
        code = 200
        if status not in ("ok", "step_limit") and not row["db_change"]:
            code = {"timeout": 504, "db_error": 503}.get(status, 502)
        row.update(http_status=code, commit=commit, version=version)
        if app.state.observer:
            try:
                row["mlflow_trace_id"] = app.state.observer.save(row, timed.intervals, start, end)
            except Exception:
                logger.warning("Трассировка недоступна. request_id=%s", row["request_id"])
        if code != 200:
            return failure(code, {502: "Ошибка провайдера модели.", 503: "Магазин временно недоступен.",
                                  504: "Истекло время ожидания модели."}[code], row)
        record(row)
        return Answer(answer=result["answer"], outcome=row["outcome"], version=version,
                      request_id=row["request_id"], mode=mode)

    return app
