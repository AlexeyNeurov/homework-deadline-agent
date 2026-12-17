"""CLI-агент: модель вызывает инструменты для чтения дедлайнов."""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tools import ToolBox, demo_rows, google_reader, simulated_failure, parse_rows, parse_course_grid

ROOT = Path(__file__).resolve().parent
SYSTEM_PROMPT = (ROOT / "prompt.txt").read_text(encoding="utf-8")
MAX_ROUNDS = 5

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_homework",
            "description": "Читает актуальные задания, мягкие и жёсткие дедлайны, статус актуальности, ссылки и номера строк из настроенной таблицы. Также возвращает дату и границы недели.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_date",
            "description": "Возвращает сегодняшнюю дату и границы текущей недели в настроенном часовом поясе.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


class AgentError(Exception):
    """Безопасная ошибка, которую можно показать пользователю."""


class OpenAIChat:
    """Клиент Chat Completions для Yandex AI Studio или OpenAI."""

    def __init__(self) -> None:
        self.provider = os.getenv("MODEL_PROVIDER", "yandex").strip().lower()
        self.force_tool_choice = self.provider != "yandex"
        if self.provider == "yandex":
            key = os.getenv("YANDEX_API_KEY", "").strip()
            folder_id = os.getenv("YANDEX_FOLDER_ID", "").strip()
            if not key or key == "your_api_key":
                raise AgentError("Укажите YANDEX_API_KEY в файле .env.")
            if not folder_id or folder_id == "your_folder_id":
                raise AgentError("Укажите YANDEX_FOLDER_ID (идентификатор каталога учебного API) в .env.")
            self.base_url = "https://ai.api.cloud.yandex.net/v1"
            model_name = os.getenv("YANDEX_MODEL", "yandexgpt/rc").strip()
            self.model = f"gpt://{folder_id}/{model_name}"
            self.headers = {"Authorization": f"Api-Key {key}", "OpenAI-Project": folder_id}
        elif self.provider == "openai":
            key = os.getenv("OPENAI_API_KEY", "").strip()
            if not key or key == "your_api_key":
                raise AgentError("Укажите OPENAI_API_KEY в файле .env.")
            self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
            self.model = os.getenv("OPENAI_MODEL", "gpt-5.4-mini").strip()
            self.headers = {"Authorization": f"Bearer {key}"}
        else:
            raise AgentError("MODEL_PROVIDER должен быть yandex или openai.")

    def __call__(self, messages: list[dict], tool_choice: Any) -> dict:
        import requests

        payload = {
            "model": self.model,
            "messages": messages,
            "tools": TOOL_DEFINITIONS,
            "tool_choice": tool_choice,
            "temperature": 0.2,
        }
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=(10, 90),
            )
        except requests.RequestException:
            raise AgentError("Не удалось подключиться к API модели. Проверьте сеть и настройки провайдера.") from None

        if not response.ok:
            raise AgentError(f"API модели вернул HTTP {response.status_code}. Проверьте ключ, каталог, модель и срок действия доступа.")
        try:
            message = response.json()["choices"][0]["message"]
            if not isinstance(message, dict):
                raise ValueError
            return message
        except (ValueError, KeyError, IndexError, TypeError):
            raise AgentError("API модели вернул неожиданный формат ответа.") from None


def run_agent(
    question: str,
    model: Callable[[list[dict], Any], dict],
    toolbox: ToolBox,
    trace: bool = False,
    log: Callable[[str], None] = print,
) -> str:
    """Цикл model → tool_calls → tool results → model → answer."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    # Yandex AI Studio поддерживает auto/none, а не принудительное имя функции.
    # Промпт требует чтения; без успешного get_homework ответ о ДЗ блокируется.
    force_tool = getattr(model, "force_tool_choice", True)
    choice: Any = {"type": "function", "function": {"name": "get_homework"}} if force_tool else "auto"
    homework_ok = False
    homework_called = False
    retry_requested = False
    last_error = "модель не вызвала инструмент чтения таблицы"

    for _ in range(MAX_ROUNDS):
        message = model(messages, choice)
        calls = message.get("tool_calls") or []
        if not calls:
            if not force_tool and not homework_called and not retry_requested:
                retry_requested = True
                messages.append({"role": "user", "content": "Для ответа сначала вызови get_homework. Не отвечай текстом до получения результата инструмента."})
                continue
            if not homework_ok:
                return f"Не удалось получить актуальные задания: {last_error}. Не могу достоверно ответить о дедлайнах."
            return (message.get("content") or "Модель вернула пустой ответ.").strip()

        if not isinstance(calls, list) or not all(isinstance(c, dict) and c.get("id") for c in calls):
            raise AgentError("Модель вернула некорректный вызов инструмента.")

        # Сохраняем tool_calls модели и связываем каждый результат по tool_call_id.
        messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
        for call in calls:
            function = call.get("function") or {}
            name = function.get("name", "")
            raw_arguments = function.get("arguments", "{}")
            log(f"[tool call] {name}")
            try:
                arguments = json.loads(raw_arguments)
            except (TypeError, ValueError):
                result = {"ok": False, "error": "Некорректный JSON аргументов инструмента"}
            else:
                result = toolbox.call(name, arguments)

            if name == "get_homework":
                homework_called = True
                homework_ok = bool(result.get("ok"))
                if not homework_ok:
                    last_error = result.get("error", "неизвестная ошибка")

            if result.get("ok"):
                summary = f"OK, задач: {len(result['tasks'])}" if "tasks" in result else "OK"
            else:
                summary = "ERROR: " + result.get("error", "неизвестная ошибка")
            log(f"[tool result] {summary}")
            if trace:
                log(json.dumps(result, ensure_ascii=False, indent=2))
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result, ensure_ascii=False),
            })

        # После обязательного чтения модель может ответить или запросить ещё инструмент.
        choice = "auto"

    raise AgentError("Достигнут лимит вызовов модели; запрос остановлен.")


def main() -> int:
    parser = argparse.ArgumentParser(description="ИИ-агент контроля дедлайнов")
    parser.add_argument("question", nargs="?", help="Вопрос; без аргумента — интерактивный режим")
    parser.add_argument("--trace", action="store_true", help="Показывать полные результаты инструментов")
    parser.add_argument("--demo-data", action="store_true", help="Вымышленные данные вместо Google Sheets; модель настоящая")
    parser.add_argument("--simulate-error", action="store_true", help="Имитировать недоступность Google Sheets")
    parser.add_argument("--check-sheet", action="store_true", help="Проверить инструмент без запроса к модели")
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        print("Установите зависимости: python -m pip install -r requirements.txt", file=sys.stderr)
        return 2

    timezone = os.getenv("AGENT_TIMEZONE", "Europe/Moscow")
    try:
        ZoneInfo(timezone)
    except ZoneInfoNotFoundError:
        print("Неизвестный часовой пояс. Проверьте AGENT_TIMEZONE и пакет tzdata.", file=sys.stderr)
        return 2

    parse_data = parse_rows
    if args.simulate_error:
        reader, source = simulated_failure, "Имитация сбоя Google Sheets"
    elif args.demo_data:
        reader, source = lambda: demo_rows(timezone), "Демонстрационные данные (НЕ Google Sheets)"
    else:
        tab = os.getenv("GOOGLE_SHEET_TAB", "Дедлайны")
        gid = os.getenv("GOOGLE_SHEET_GID", "").strip()
        layout = os.getenv("GOOGLE_SHEET_LAYOUT", "course").strip().lower()
        if layout not in {"course", "simple"}:
            print("GOOGLE_SHEET_LAYOUT должен быть course или simple.", file=sys.stderr)
            return 2
        reader, source = google_reader(tab, gid, layout), f"Google Sheets: gid={gid}" if gid else f"Google Sheets: {tab}"
        if layout == "course":
            parse_data = lambda grid, _: parse_course_grid(grid, datetime.now(ZoneInfo(timezone)))

    toolbox = ToolBox(reader, source, timezone, parser=parse_data)
    print(f"Источник: {source}; часовой пояс: {timezone}")
    if args.check_sheet:
        result = toolbox.call("get_homework", {})
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["ok"] else 1

    try:
        model = OpenAIChat()
        print(f"Модель: {model.model}")
        if args.question:
            answer = run_agent(args.question, model, toolbox, args.trace)
            print(f"\nОтвет агента:\n{answer}")
            return 0

        print("Задайте вопрос о домашних заданиях. Для выхода: exit.")
        while True:
            try:
                question = input("\nВы: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if question.lower() in {"exit", "quit", "выход"}:
                return 0
            if question:
                try:
                    answer = run_agent(question, model, toolbox, args.trace)
                    print(f"\nАгент: {answer}")
                except AgentError as error:
                    print(f"Ошибка агента: {error}", file=sys.stderr)
    except AgentError as error:
        print(f"Ошибка агента: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
