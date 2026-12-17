"""Инструменты агента. Доступ к Google Sheets только на чтение."""

import math
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote
from zoneinfo import ZoneInfo

HEADERS = ("Предмет", "Задание", "Дедлайн", "Статус")
COURSE_HEADERS = ("Дисциплина", "Название ДЗ", "Источник (Link)", "Мягкий Дедлайн", "Жесткий Дедлайн", "До мягкого", "До жесткого")
COURSE_FIELDS = (
    "sheets(properties(sheetId,title),"
    "data(startRow,startColumn,rowData(values("
    "effectiveValue,formattedValue,hyperlink,"
    "effectiveFormat(numberFormat(type),textFormat(strikethrough)),"
    "textFormatRuns(format(strikethrough))"
    "))))"
)
STATUSES = {status.casefold(): status for status in ("Не начато", "В процессе", "Выполнено")}
SHEETS_SCOPE = "https://www.googleapis.com/auth/spreadsheets.readonly"
MAX_TASKS = 200


class ToolError(Exception):
    """Ожидаемая ошибка чтения данных, без ключей и внутренних деталей."""


def local_date(timezone: str) -> date:
    return datetime.now(ZoneInfo(timezone)).date()


def calendar_context(today: date, timezone: str) -> dict:
    monday = today - timedelta(days=today.weekday())
    return {
        "today": today.isoformat(),
        "timezone": timezone,
        "week_start": monday.isoformat(),
        "week_end": (monday + timedelta(days=6)).isoformat(),
    }


def parse_deadline(value: Any) -> date:
    # Google Sheets возвращает настоящие даты числом дней с начала своей эпохи.
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value) or value != int(value):
            raise ValueError("ожидается дата без времени")
        return date(1899, 12, 30) + timedelta(days=int(value))
    text = str(value).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return date.fromisoformat(text)
    if re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{4}", text):
        return datetime.strptime(text, "%d.%m.%Y").date()
    raise ValueError("неизвестный формат даты")


def parse_rows(rows: list[list], today: date) -> dict:
    if not rows or tuple(str(x).strip() for x in rows[0]) != HEADERS:
        raise ToolError("Первая строка должна содержать: Предмет, Задание, Дедлайн, Статус")

    tasks, warnings = [], []
    for row_number, raw in enumerate(rows[1:MAX_TASKS + 1], start=2):
        if not any(str(cell).strip() for cell in raw):
            continue
        cells = list(raw[:4]) + [""] * max(0, 4 - len(raw))
        subject, title = (str(cell).strip() for cell in cells[:2])
        status = STATUSES.get(str(cells[3]).strip().casefold())
        if not subject or not title:
            warnings.append(f"Строка {row_number}: отсутствует предмет или название задания; пропущена")
            continue
        try:
            deadline = parse_deadline(cells[2])
        except (ValueError, OverflowError):
            warnings.append(f"Строка {row_number}: некорректная или отсутствующая дата; пропущена")
            continue
        if status is None:
            warnings.append(f"Строка {row_number}: неизвестный статус; нельзя установить, выполнено ли задание")
        days = (deadline - today).days
        tasks.append({
            "row": row_number,
            "subject": subject,
            "title": title,
            "deadline": deadline.isoformat(),
            "status": status or "Неизвестно",
            "days_until": days,
            "overdue": None if status is None else days < 0 and status != "Выполнено",
        })
    if len(rows) > MAX_TASKS:
        warnings.append(f"Достигнут предел чтения {MAX_TASKS} строк заданий; дополнительные строки не проверены")
    tasks.sort(key=lambda task: (task["deadline"], task["row"]))
    return {"layout": "simple", "tasks": tasks, "warnings": warnings}


def cell_value(cell: dict) -> Any:
    value = cell.get("effectiveValue", {})
    for key in ("numberValue", "stringValue", "boolValue"):
        if key in value:
            return value[key]
    return cell.get("formattedValue", "")


def cell_text(cell: dict) -> str:
    return str(cell.get("formattedValue", cell_value(cell))).strip()


def cell_struck(cell: dict) -> bool:
    if cell.get("effectiveFormat", {}).get("textFormat", {}).get("strikethrough") is True:
        return True
    runs = cell.get("textFormatRuns", [])
    return bool(runs) and all(run.get("format", {}).get("strikethrough") is True for run in runs)


def parse_course_deadline(cell: dict, days_cell: dict, now: datetime) -> dict | None:
    """Дата/время из ячейки. DATE без времени действует до конца дня."""
    value = cell_value(cell)
    if value == "" or value is None:
        return None
    shown = cell_text(cell)
    number_type = cell.get("effectiveFormat", {}).get("numberFormat", {}).get("type", "")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value):
            raise ValueError("некорректная дата")
        deadline = datetime(1899, 12, 30) + timedelta(seconds=round(value * 86400))
        has_time = number_type == "DATE_TIME" or bool(re.search(r"\d{1,2}:\d{2}", shown))
        if not number_type and value != int(value):
            has_time = True
    else:
        deadline = None
        has_time = False
        for date_format in ("%d.%m.%Y", "%d.%m.%y", "%Y-%m-%d"):
            for time_format in (" %H:%M:%S", " %H:%M", ""):
                try:
                    deadline = datetime.strptime(str(value).strip(), date_format + time_format)
                    has_time = bool(time_format)
                    break
                except ValueError:
                    continue
            if deadline is not None:
                break
        if deadline is None:
            raise ValueError("неизвестный формат дедлайна")

    days_left = (deadline.date() - now.date()).days
    sheet_days = cell_value(days_cell)
    return {
        "date": deadline.date().isoformat(),
        "time": deadline.strftime("%H:%M:%S" if deadline.second else "%H:%M") if has_time else None,
        "calendar_days_until": days_left,
        "days_from_sheet": sheet_days if sheet_days != "" else None,
        "overdue": now.replace(tzinfo=None) > deadline if has_time else days_left < 0,
    }


def parse_course_grid(payload: dict, now: datetime) -> dict:
    """Реальная учебная таблица: заголовок B2:H2, задания начинаются со строки 3."""
    grids = [grid for sheet in payload.get("sheets", []) for grid in sheet.get("data", [])]
    if len(grids) != 1:
        raise ToolError("Не найден диапазон B2:H202 листа с дедлайнами")
    grid = grids[0]
    if grid.get("startRow") != 1 or grid.get("startColumn") != 1:
        raise ToolError("Ожидался диапазон, начинающийся с B2")
    rows = grid.get("rowData", [])
    def normalized(text):
        return " ".join(text.casefold().replace("ё", "е").split())
    header = tuple(normalized(cell_text(cell)) for cell in rows[0].get("values", [])[:7]) if rows else ()
    if header != tuple(normalized(text) for text in COURSE_HEADERS):
        raise ToolError("В B2:H2 ожидались столбцы: Дисциплина, Название ДЗ, Источник (Link), Мягкий Дедлайн, Жесткий Дедлайн, До мягкого, До жесткого")

    tasks, warnings = [], []
    for row_number, raw in enumerate(rows[1:MAX_TASKS + 1], start=3):
        cells = list(raw.get("values", [])[:7])
        cells += [{} for _ in range(7 - len(cells))]
        subject, title = cell_text(cells[0]), cell_text(cells[1])
        if not subject and not title:
            continue
        if not subject or not title:
            warnings.append(f"Строка {row_number}: отсутствует дисциплина или название ДЗ; пропущена")
            continue
        crossed = cell_struck(cells[0]) or cell_struck(cells[1])
        deadlines = {}
        for label, date_col, days_col in (("soft_deadline", 3, 5), ("hard_deadline", 4, 6)):
            try:
                deadlines[label] = parse_course_deadline(cells[date_col], cells[days_col], now)
            except (ValueError, OverflowError):
                deadlines[label] = None
                warnings.append(f"Строка {row_number}: не удалось разобрать {'мягкий' if label == 'soft_deadline' else 'жёсткий'} дедлайн")
        link = cells[2].get("hyperlink") or cell_text(cells[2])
        tasks.append({
            "row": row_number,
            "subject": subject,
            "title": title,
            "source_link": link if re.match(r"^https?://", link, re.I) else None,
            "course_status": "Закрыто или неактуально" if crossed else "Активно (не зачёркнуто)",
            "crossed_out": crossed,
            **deadlines,
        })
    if len(rows) > MAX_TASKS:
        warnings.append(f"Достигнут предел чтения {MAX_TASKS} строк заданий; дополнительные строки не проверены")
    return {
        "layout": "course",
        "personal_status_available": False,
        "course_status_note": "Зачёркнутые строки закрыты или неактуальны для курса; личные отметки о сдаче в таблице отсутствуют.",
        "reference_time": now.isoformat(timespec="minutes"),
        "tasks": tasks,
        "warnings": warnings,
    }


def sheets_payload(response) -> dict:
    if not response.ok:
        explanations = {
            400: "Проверьте название листа и диапазон",
            401: "Проверьте ключ сервисного аккаунта",
            403: "Включите Sheets API и предоставьте сервисному аккаунту доступ на чтение",
            404: "Таблица не найдена или недоступна сервисному аккаунту",
            429: "Превышен лимит запросов; повторите позже",
        }
        raise ToolError(f"Google Sheets API: HTTP {response.status_code}. {explanations.get(response.status_code, 'Повторите позже')}")
    try:
        value = response.json()
        if not isinstance(value, dict):
            raise ValueError
        return value
    except (TypeError, ValueError):
        raise ToolError("Google Sheets API вернул неожиданный формат данных") from None


def resolve_sheet_title(metadata: dict, gid: str) -> str:
    for sheet in metadata.get("sheets", []):
        props = sheet.get("properties", {})
        if str(props.get("sheetId")) == gid and props.get("title"):
            return props["title"]
    raise ToolError(f"Лист с gid={gid} не найден в таблице")


def google_reader(tab: str, gid: str = "", layout: str = "simple") -> Callable[[], Any]:
    """Читает данные; для учебного листа дополнительно получает формат ячеек."""
    def read() -> Any:
        sheet_id = os.getenv("GOOGLE_SHEET_ID", "").strip()
        key_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
        if not sheet_id or not re.fullmatch(r"[A-Za-z0-9_-]+", sheet_id):
            raise ToolError("Укажите ID таблицы в GOOGLE_SHEET_ID (не полный URL)")
        if gid and not re.fullmatch(r"\d+", gid):
            raise ToolError("GOOGLE_SHEET_GID должен содержать только цифры из ссылки на лист")
        if not key_path or not Path(key_path).is_file():
            raise ToolError("Не найден JSON-ключ сервисного аккаунта Google")

        import requests
        from google.auth.exceptions import GoogleAuthError
        from google.auth.transport.requests import AuthorizedSession
        from google.oauth2 import service_account

        try:
            credentials = service_account.Credentials.from_service_account_file(key_path, scopes=[SHEETS_SCOPE])
        except (ValueError, OSError, GoogleAuthError):
            raise ToolError("Не удалось прочитать JSON-ключ сервисного аккаунта") from None

        base_url = f"https://sheets.googleapis.com/v4/spreadsheets/{sheet_id}"
        try:
            with AuthorizedSession(credentials) as session:
                title = tab
                if gid:
                    meta = session.get(base_url, params={"fields": "sheets(properties(sheetId,title))"}, timeout=(10, 30))
                    title = resolve_sheet_title(sheets_payload(meta), gid)
                safe_tab = title.replace("'", "''")
                if layout == "course":
                    sheet_range = f"'{safe_tab}'!B2:H{MAX_TASKS + 2}"
                    response = session.get(base_url, params={"ranges": sheet_range, "fields": COURSE_FIELDS}, timeout=(10, 30))
                    return sheets_payload(response)
                sheet_range = f"'{safe_tab}'!A1:D{MAX_TASKS + 1}"
                url = f"{base_url}/values/{quote(sheet_range, safe='')}"
                response = session.get(url, params={"valueRenderOption": "UNFORMATTED_VALUE", "dateTimeRenderOption": "SERIAL_NUMBER"}, timeout=(10, 30))
        except (requests.RequestException, GoogleAuthError):
            raise ToolError("Google Sheets API недоступен или не удалось пройти авторизацию") from None
        try:
            values = sheets_payload(response).get("values", [])
            if not isinstance(values, list) or not all(isinstance(row, list) for row in values):
                raise ValueError
            return values
        except (TypeError, ValueError, AttributeError):
            raise ToolError("Google Sheets API вернул неожиданный формат данных") from None

    return read


def demo_rows(timezone: str) -> list[list]:
    today = local_date(timezone)
    return [
        list(HEADERS),
        ["Математика", "Решить задачи № 1–10", (today - timedelta(days=2)).isoformat(), "Не начато"],
        ["Python", "Разработать ИИ-агента", today.isoformat(), "В процессе"],
        ["Английский", "Написать эссе", (today + timedelta(days=2)).isoformat(), "Выполнено"],
        ["История", "Подготовить доклад", (today + timedelta(days=4)).isoformat(), "Не начато"],
    ]


def simulated_failure() -> list[list]:
    raise ToolError("Имитация сбоя: Google Sheets API временно недоступен (HTTP 503)")


class ToolBox:
    def __init__(self, reader: Callable[[], Any], source: str, timezone: str, today: Callable[[], date] | None = None, parser: Callable[[Any, date], dict] = parse_rows):
        self.reader = reader
        self.source = source
        self.timezone = timezone
        self.today = today or (lambda: local_date(timezone))
        self.parser = parser

    def call(self, name: str, arguments: Any) -> dict:
        """Белый список функций; все исключения передаются модели безопасно."""
        if name not in {"get_homework", "get_current_date"}:
            return {"ok": False, "error": "Инструмент не разрешён"}
        if not isinstance(arguments, dict) or arguments:
            return {"ok": False, "error": "Этот инструмент не принимает аргументы"}
        try:
            context = calendar_context(self.today(), self.timezone)
            if name == "get_current_date":
                return {"ok": True, **context}
            parsed = self.parser(self.reader(), date.fromisoformat(context["today"]))
            return {"ok": True, "source": self.source, **context, **parsed}
        except ToolError as error:
            return {"ok": False, "error": str(error)}
        except ImportError:
            return {"ok": False, "error": "Не установлены зависимости Google Sheets API"}
        except Exception:
            return {"ok": False, "error": "Неожиданная ошибка инструмента; данные не получены"}
