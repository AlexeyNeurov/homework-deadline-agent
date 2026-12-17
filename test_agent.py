"""Автоматические проверки без интернета, ключей и платных вызовов модели."""

import copy
import json
import os
import unittest
from datetime import date, datetime, timedelta
from unittest.mock import patch

from agent import AgentError, OpenAIChat, run_agent
from tools import HEADERS, COURSE_HEADERS, COURSE_FIELDS, ToolBox, ToolError, parse_deadline, parse_rows, parse_course_deadline, parse_course_grid, resolve_sheet_title, simulated_failure

TODAY = date(2026, 12, 16)
ROWS = [
    list(HEADERS),
    ["Математика", "Задачи № 1–10", "2026-12-14", "Не начато"],
    ["Python", "ИИ-агент", "2026-12-16", "В процессе"],
    ["Английский", "Эссе", "2026-12-15", "Выполнено"],
    ["История", "Доклад", "20.12.2026", "Не начато"],
]


def make_toolbox(reader=lambda: ROWS):
    return ToolBox(reader, "Тестовая таблица", "Europe/Moscow", today=lambda: TODAY)


class ScriptedModel:
    """Заглушка модели: сначала вызывает инструмент, затем читает его JSON."""

    def __init__(self, respond):
        self.respond = respond
        self.requests = []

    def __call__(self, messages, tool_choice):
        self.requests.append((copy.deepcopy(messages), tool_choice))
        if len(self.requests) == 1:
            return {"content": None, "tool_calls": [{
                "id": "call_test_1", "type": "function",
                "function": {"name": "get_homework", "arguments": "{}"},
            }]}
        tool_message = messages[-1]
        assert tool_message["role"] == "tool"
        assert tool_message["tool_call_id"] == "call_test_1"
        result = json.loads(tool_message["content"])
        return {"content": self.respond(result)}


class Tests(unittest.TestCase):
    def test_normal_request(self):
        """1. Обычный запрос: модель получает строки, даты и статусы."""
        def respond(result):
            self.assertTrue(result["ok"])
            overdue = [t for t in result["tasks"] if t["overdue"] is True]
            self.assertEqual(len(overdue), 1)
            return f"Просрочено: {overdue[0]['title']}, строка {overdue[0]['row']}"

        model = ScriptedModel(respond)
        logs = []
        answer = run_agent("Какие ДЗ просрочены?", model, make_toolbox(), log=logs.append)
        self.assertIn("Задачи № 1–10, строка 2", answer)
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(model.requests[0][1]["function"]["name"], "get_homework")
        self.assertIn("[tool call] get_homework", logs)

    def test_missing_data(self):
        """2. Нет баллов в данных, агент передаёт модели только реальные поля."""
        def respond(result):
            task = next(t for t in result["tasks"] if t["subject"] == "Python")
            self.assertNotIn("points", task)
            return "В таблице информация о баллах отсутствует."

        answer = run_agent("Сколько баллов за Python?", ScriptedModel(respond), make_toolbox(), log=lambda _: None)
        self.assertIn("отсутствует", answer)

    def test_tool_failure(self):
        """3. Сбой: реальный диспетчер передаёт модели ошибку и не выдумывает ДЗ."""
        def respond(result):
            self.assertFalse(result["ok"])
            self.assertIn("503", result["error"])
            return "У вас якобы есть пять задач."  # недостоверный ответ должен быть заблокирован

        model = ScriptedModel(respond)
        answer = run_agent("Что сдать?", model, make_toolbox(simulated_failure), log=lambda _: None)
        self.assertIn("503", answer)
        self.assertNotIn("пять задач", answer)
        self.assertEqual(len(model.requests), 2)

    def test_completed_and_today_not_overdue(self):
        result = parse_rows(ROWS, TODAY)
        tasks = {task["subject"]: task for task in result["tasks"]}
        self.assertFalse(tasks["Английский"]["overdue"])
        self.assertFalse(tasks["Python"]["overdue"])
        self.assertEqual(tasks["Python"]["days_until"], 0)

    def test_date_formats(self):
        serial = (TODAY - date(1899, 12, 30)).days
        for value in ("2026-12-16", "16.12.2026", serial, float(serial)):
            self.assertEqual(parse_deadline(value), TODAY)
        for bad in ("", "31.02.2026", 46000.5, True, "12/16/2026"):
            with self.assertRaises((ValueError, OverflowError)):
                parse_deadline(bad)

    def test_bad_rows(self):
        result = parse_rows([list(HEADERS), ["", ""], ["Python", "ДЗ", "", "Не начато"], ["История", "ДЗ", "2026-12-01", "?"]], TODAY)
        self.assertEqual(len(result["tasks"]), 1)
        self.assertIsNone(result["tasks"][0]["overdue"])
        self.assertEqual(result["tasks"][0]["row"], 4)
        self.assertEqual(len(result["warnings"]), 2)

    def test_header_and_empty_sheet(self):
        with self.assertRaises(ToolError):
            parse_rows([["Предмет"]], TODAY)
        self.assertEqual(parse_rows([list(HEADERS)], TODAY)["tasks"], [])

    def test_date_tool_and_allowlist(self):
        tools = make_toolbox()
        value = tools.call("get_current_date", {})
        self.assertEqual(value["week_start"], "2026-12-14")
        self.assertEqual(value["week_end"], "2026-12-20")
        self.assertFalse(tools.call("delete_sheet", {})["ok"])
        self.assertFalse(tools.call("get_homework", {"range": "Secrets!A1"})["ok"])

    def test_model_cannot_answer_without_tool(self):
        answer = run_agent("Какие ДЗ?", lambda *_: {"content": "Выдуманное ДЗ"}, make_toolbox())
        self.assertNotIn("Выдуманное ДЗ", answer)
        self.assertIn("Не удалось получить", answer)

    def test_call_limit(self):
        def model(*_):
            return {"tool_calls": [{"id": "loop", "function": {"name": "get_current_date", "arguments": "{}"}}]}
        with self.assertRaises(AgentError):
            run_agent("Дата?", model, make_toolbox(), log=lambda _: None)

    def test_yandex_config(self):
        # В тесте только вымышленные ключ и ID, сеть не используется.
        with patch.dict(os.environ, {"MODEL_PROVIDER": "yandex", "YANDEX_API_KEY": "test-key", "YANDEX_FOLDER_ID": "test-folder", "YANDEX_MODEL": "yandexgpt/rc"}, clear=True):
            client = OpenAIChat()
            self.assertFalse(client.force_tool_choice)
            self.assertEqual(client.base_url, "https://ai.api.cloud.yandex.net/v1")
            self.assertEqual(client.model, "gpt://test-folder/yandexgpt/rc")
            self.assertEqual(client.headers["Authorization"], "Api-Key test-key")
            self.assertEqual(client.headers["OpenAI-Project"], "test-folder")

    def test_yandex_auto_retry(self):
        model = ScriptedModel(lambda data: f"Задач: {len(data['tasks'])}")
        model.force_tool_choice = False
        calls = []

        def sometimes_misses_tool(messages, choice):
            calls.append(choice)
            if len(calls) == 1:
                return {"content": "Непроверенный ответ"}
            return model(messages, choice)

        sometimes_misses_tool.force_tool_choice = False
        answer = run_agent("Что сдать?", sometimes_misses_tool, make_toolbox(), log=lambda _: None)
        self.assertEqual(answer, "Задач: 4")
        self.assertEqual(calls, ["auto", "auto", "auto"])

    def test_sheet_gid(self):
        metadata = {"sheets": [{"properties": {"sheetId": 0, "title": "Лист 1"}}, {"properties": {"sheetId": 123, "title": "ДЗ"}}]}
        self.assertEqual(resolve_sheet_title(metadata, "123"), "ДЗ")
        with self.assertRaises(ToolError):
            resolve_sheet_title(metadata, "999")

    def test_course_fields(self):
        level = 0
        for ch in COURSE_FIELDS:
            if ch == "(":
                level += 1
            elif ch == ")":
                level -= 1
            self.assertGreaterEqual(level, 0)
        self.assertEqual(level, 0)
        self.assertIn("strikethrough", COURSE_FIELDS)

    def test_course_deadline_formats_and_time(self):
        now = datetime(2026, 12, 17, 18, 30)
        day = (date(2026, 12, 17) - date(1899, 12, 30)).days
        deadline = parse_course_deadline({"effectiveValue": {"numberValue": day + (17 * 60 + 15) / 1440}, "formattedValue": "17.12.26 17:15", "effectiveFormat": {"numberFormat": {"type": "DATE_TIME"}}}, {}, now)
        self.assertEqual(deadline["time"], "17:15")
        self.assertTrue(deadline["overdue"])
        self.assertFalse(parse_course_deadline({"formattedValue": "17.12.26"}, {}, now)["overdue"])
        self.assertFalse(parse_course_deadline({"formattedValue": "17.12.2026 23:59"}, {}, now)["overdue"])
        self.assertTrue(parse_course_deadline({"formattedValue": "17.12.26 0:00"}, {}, now)["overdue"])
        self.assertIsNone(parse_course_deadline({}, {}, now))

    def test_course_grid(self):
        def cell(text, struck=False):
            return {"formattedValue": text, "effectiveFormat": {"textFormat": {"strikethrough": struck}}}
        rows = [
            {"values": [cell(x) for x in COURSE_HEADERS]},
            {"values": [cell("Python"), cell("ДЗ-6"), cell("https://example.com/task"), cell("17.12.26 23:59"), cell("20.12.26"), cell("0"), cell("3")]},
            {"values": [cell("Python", True), cell("ДЗ-1", True), cell("https://example.com/old"), cell("11.12.26"), cell("13.12.26")]},
            {"values": [cell("Математика"), cell("ДЗ-4"), {}, {}, cell("21.12.26 0:00")]},
        ]
        grid = {"sheets": [{"data": [{"startRow": 1, "startColumn": 1, "rowData": rows}]}]}
        value = parse_course_grid(grid, datetime(2026, 12, 17, 18, 0))
        self.assertFalse(value["personal_status_available"])
        self.assertEqual([task["row"] for task in value["tasks"]], [3, 4, 5])
        active, closed, only_hard = value["tasks"]
        self.assertFalse(active["crossed_out"])
        self.assertEqual(active["source_link"], "https://example.com/task")
        self.assertEqual(active["soft_deadline"]["time"], "23:59")
        self.assertFalse(active["soft_deadline"]["overdue"])
        self.assertEqual(active["hard_deadline"]["calendar_days_until"], 3)
        self.assertTrue(closed["crossed_out"])
        self.assertIn("Закрыто", closed["course_status"])
        self.assertIsNone(only_hard["soft_deadline"])
        self.assertEqual(only_hard["hard_deadline"]["time"], "00:00")

    def test_course_incorrect_headers(self):
        value = {"sheets": [{"data": [{"startRow": 1, "startColumn": 1, "rowData": [{"values": [{"formattedValue": "Неверно"}]}]}]}]}
        with self.assertRaises(ToolError):
            parse_course_grid(value, datetime(2026, 12, 17))

    def test_course_overdue_soft_hard_separate(self):
        def cell(x):
            return {"formattedValue": x}
        rows = [{"values": [cell(x) for x in COURSE_HEADERS]}, {"values": [cell("Дисциплина"), cell("ДЗ"), {}, cell("16.12.26"), cell("20.12.26")]}]
        grid = {"sheets": [{"data": [{"startRow": 1, "startColumn": 1, "rowData": rows}]}]}
        tools = ToolBox(lambda: grid, "Курс", "Europe/Moscow", today=lambda: TODAY, parser=lambda data, _: parse_course_grid(data, datetime(2026, 12, 17)))
        result = tools.call("get_homework", {})
        self.assertTrue(result["ok"])
        self.assertTrue(result["tasks"][0]["soft_deadline"]["overdue"])
        self.assertFalse(result["tasks"][0]["hard_deadline"]["overdue"])


if __name__ == "__main__":
    unittest.main()
