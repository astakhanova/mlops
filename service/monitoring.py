"""Журнал запросов к сервису прогноза и дашборд на SQLite."""

import math
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter

from flask import g, render_template, request

DEFAULT_DB = Path(__file__).with_name("monitoring.db")
INPUT_FIELDS = ("area", "rooms", "floor", "total_floors")
HISTORY_LIMIT = 100

SCHEMA = """
CREATE TABLE IF NOT EXISTS request_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at_utc TEXT NOT NULL,
    model_name TEXT NOT NULL,
    area REAL,
    rooms REAL,
    floor REAL,
    total_floors REAL,
    predicted_price INTEGER,
    status_code INTEGER NOT NULL,
    duration_ms REAL NOT NULL CHECK(duration_ms >= 0)
)
"""


def utc_timestamp(hours_ago=0):
    """Единый UTC-формат для записи и фильтрации времени."""
    return (datetime.now(UTC) - timedelta(hours=hours_ago)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def open_db(path):
    """Новое соединение на операцию; таблица создаётся при первом обращении."""
    conn = sqlite3.connect(path, timeout=5)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(SCHEMA)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_log_time ON request_log(created_at_utc)"
        )
        conn.commit()
    except Exception:
        conn.close()
        raise
    return conn


def numeric_value(value):
    """Сохраняем только числа; произвольные строки, JSON и токены не пишем."""
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def write_request(path, model_name, data, price, status_code, duration_ms):
    fields = data if isinstance(data, dict) else {}
    inputs = [numeric_value(fields.get(key)) for key in INPUT_FIELDS]
    with closing(open_db(path)) as conn, conn:
        conn.execute(
            """
            INSERT INTO request_log (
                created_at_utc, model_name, area, rooms, floor, total_floors,
                predicted_price, status_code, duration_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (utc_timestamp(), model_name, *inputs, price, status_code, duration_ms),
        )


def dashboard_data(path, period="all"):
    """Итоги по всему выбранному периоду, история только за последние 100 запросов."""
    where = "WHERE created_at_utc >= ?" if period == "24h" else ""
    params = (utc_timestamp(hours_ago=24),) if period == "24h" else ()

    with closing(open_db(path)) as conn:
        # Все SELECT в одном снимке: новый запрос не изменит итог посреди расчёта.
        conn.execute("BEGIN")
        summary = conn.execute(
            f"""
            SELECT COUNT(*) AS total,
                   COALESCE(SUM(CASE WHEN status_code BETWEEN 200 AND 299
                                    THEN 1 ELSE 0 END), 0) AS success,
                   AVG(CASE WHEN status_code BETWEEN 200 AND 299
                            THEN predicted_price END) AS avg_price,
                   AVG(duration_ms) AS avg_ms
            FROM request_log {where}
            """,
            params,
        ).fetchone()
        total = summary["total"]

        # p95 по правилу ближайшего ранга: элемент ceil(0.95 * N).
        p95 = None
        if total:
            p95 = conn.execute(
                f"""
                SELECT duration_ms FROM request_log {where}
                ORDER BY duration_ms
                LIMIT 1 OFFSET ?
                """,
                (*params, math.ceil(0.95 * total) - 1),
            ).fetchone()["duration_ms"]

        status_rows = conn.execute(
            f"""
            SELECT status_code, COUNT(*) AS count
            FROM request_log {where}
            GROUP BY status_code ORDER BY status_code
            """,
            params,
        ).fetchall()

        recent = conn.execute(
            f"""
            SELECT * FROM request_log {where}
            ORDER BY id DESC LIMIT ?
            """,
            (*params, HISTORY_LIMIT),
        ).fetchall()

    return {
        "total": total,
        "success": summary["success"],
        "errors": total - summary["success"],
        "success_rate": 100 * summary["success"] / total if total else None,
        "avg_price": summary["avg_price"],
        "avg_ms": summary["avg_ms"],
        "p95_ms": p95,
        "codes": [
            {
                "code": row["status_code"],
                "count": row["count"],
                "percent": 100 * row["count"] / total,
            }
            for row in status_rows
        ],
        "recent": [dict(row) for row in recent],
    }


def register_monitoring(app):
    """Подключение журнала без изменения контракта API предсказаний."""
    app.config.setdefault("MONITORING_DB_PATH", os.getenv("MONITORING_DB_PATH", str(DEFAULT_DB)))

    @app.before_request
    def begin_prediction():
        if request.method == "POST" and request.path == "/api/numbers":
            g.prediction_started = perf_counter()

    @app.after_request
    def finish_prediction(response):
        started = getattr(g, "prediction_started", None)
        if started is None:
            return response

        # Время обработчика Flask (до записи журнала), а не сетевой RTT клиента.
        duration_ms = max(0.0, (perf_counter() - started) * 1000)
        payload = response.get_json(silent=True)
        price = None
        if (
            response.status_code == 200
            and isinstance(payload, dict)
            and payload.get("status") == "success"
        ):
            price = payload.get("data")

        # Не сохраняем содержимое запроса с неверным токеном.
        data = {} if response.status_code in (401, 403) else request.get_json(silent=True)
        try:
            write_request(
                app.config["MONITORING_DB_PATH"],
                app.config.get("ACTIVE_MODEL", "unknown"),
                data,
                price,
                response.status_code,
                duration_ms,
            )
        except (sqlite3.Error, OverflowError):
            # Сбой журнала не должен подменять уже рассчитанный ответ модели.
            app.logger.exception("Не удалось записать запрос в журнал мониторинга")
        return response

    @app.get("/dashboard")
    def dashboard():
        period = request.args.get("period", "all")
        if period not in ("all", "24h"):
            return "Неизвестный период", 400
        try:
            stats = dashboard_data(app.config["MONITORING_DB_PATH"], period)
        except sqlite3.Error:
            app.logger.exception("Не удалось прочитать журнал мониторинга")
            return "Журнал временно недоступен", 503
        return render_template("monitoring_dashboard.html", stats=stats, period=period)
