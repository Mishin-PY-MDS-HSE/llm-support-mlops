"""Сборка, запуск и проверка локального контейнера без платных вызовов."""
import json
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

from smoke_api import check

ROOT = Path(__file__).resolve().parent
NAME = "course-support-api"


def command(*args, capture=True):
    p = subprocess.run(args, cwd=ROOT, check=True, text=True,
                       stdout=subprocess.PIPE if capture else None)
    return p.stdout.strip() if capture else None


def main():
    if command("docker", "info", "--format", "{{.OSType}}") != "linux":
        raise SystemExit("В Docker Desktop выберите Linux containers.")
    if NAME in command("docker", "ps", "-a", "--format", "{{.Names}}").splitlines():
        raise SystemExit("Контейнер course-support-api уже существует. Проверьте docker ps -a и раздел Docker в README.md.")
    commit = command("git", "rev-parse", "HEAD")
    image = "course-support:" + commit[:8]
    print("Сборка", image, flush=True)
    command("docker", "build", "--build-arg", f"GIT_COMMIT={commit}", "-t", image, ".", capture=False)
    cid = command("docker", "run", "-d", "--name", NAME, "-p", "127.0.0.1:8001:8000",
                  "--mount", "type=volume,source=course-support-data,target=/var/lib/shop",
                  image)
    print("Контейнер", cid[:12], flush=True)
    try:
        for _ in range(45):
            state = json.loads(command("docker", "inspect", "--format", "{{json .State}}", cid))
            if not state["Running"]:
                raise SystemExit("Контейнер завершился при запуске.")
            if state["Health"]["Status"] == "healthy":
                break
            time.sleep(1)
        else:
            raise SystemExit("Контейнер не прошёл healthcheck за 45 секунд.")
        url = "http://127.0.0.1:8001"
        with urlopen(url + "/version", timeout=5) as response:
            version = json.load(response)
        if version["commit"] != commit or version["profile"] != "candidate":
            raise SystemExit("Версия сервиса отличается от ожидаемой.")
        check(url)
        print("Проверка пройдена. Swagger:", url + "/docs")
    except (Exception, SystemExit):
        command("docker", "logs", "--tail", "30", cid, capture=False)
        raise


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"Ошибка команды {error.cmd[0]} {error.cmd[1]}. См. сообщение выше.") from None
