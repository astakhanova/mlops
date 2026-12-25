"""Один интеграционный тест: HTTP API → SQLite → дашборд."""

import sqlite3
from contextlib import closing

import pytest

from service import app as flask_app
from service import monitoring, predict


def test_prediction_requests_appear_on_dashboard(tmp_path, monkeypatch):
    db_path = tmp_path / "test_monitoring.db"
    monkeypatch.setitem(flask_app.app.config, "TESTING", True)
    monkeypatch.setitem(flask_app.app.config, "MONITORING_DB_PATH", str(db_path))
    monkeypatch.setitem(flask_app.app.config, "ACTIVE_MODEL", "baseline_const")
    monkeypatch.setitem(flask_app.app.config, "predict", predict.baseline_const)
    monkeypatch.setitem(flask_app.tokens, "monitor-test-token", "tester")

    # Две воспроизводимые задержки: 50 мс и 150 мс, без sleep.
    times = iter((10.0, 10.05, 20.0, 20.15))
    monkeypatch.setattr(monitoring, "perf_counter", lambda: next(times))

    client = flask_app.app.test_client()
    headers = {"Authorization": "Bearer monitor-test-token"}
    valid = {"area": 50, "rooms": 2, "floor": 3, "total_floors": 12}

    ok = client.post("/api/numbers", json=valid, headers=headers)
    assert ok.status_code == 200
    assert ok.get_json()["data"] == 10_000_000

    bad = client.post("/api/numbers", json={**valid, "floor": 13}, headers=headers)
    assert bad.status_code == 400

    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT status_code, predicted_price, duration_ms FROM request_log ORDER BY id"
        ).fetchall()
    assert len(rows) == 2
    assert rows[0][:2] == (200, 10_000_000)
    assert rows[1][:2] == (400, None)
    assert rows[0][2] == pytest.approx(50)
    assert rows[1][2] == pytest.approx(150)

    stats = monitoring.dashboard_data(db_path, "24h")
    assert stats["total"] == 2
    assert stats["success"] == 1
    assert stats["errors"] == 1
    assert stats["success_rate"] == 50
    assert stats["avg_price"] == 10_000_000
    assert stats["avg_ms"] == pytest.approx(100)
    assert stats["p95_ms"] == pytest.approx(150)

    page = client.get("/dashboard?period=24h")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert 'id="total-count">2</div>' in html
    assert 'id="success-rate">50.0%</div>' in html
    assert 'id="p95-ms">150.0 мс</div>' in html
    assert "HTTP 200" in html and "HTTP 400" in html
    assert "monitor-test-token" not in html
    
def test_prediction_without_valid_token(tmp_path, monkeypatch):
    db_path = tmp_path / "test_auth.db"

    monkeypatch.setitem(
        flask_app.app.config, "MONITORING_DB_PATH", str(db_path)
    )
    monkeypatch.setattr(
        flask_app, "tokens", {"valid-test-token": "tester"}
    )

    def fail_if_called(_):
        pytest.fail("Модель не должна вызываться без авторизации")

    monkeypatch.setitem(
        flask_app.app.config, "predict", fail_if_called
    )

    client = flask_app.app.test_client()

    response = client.post(
        "/api/numbers",
        json={
            "area": 50,
            "rooms": 2,
            "floor": 3,
            "total_floors": 12,
        },
        headers={"Authorization": "Bearer invalid-token"},
    )

    assert response.status_code == 401

    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT status_code, predicted_price, area "
            "FROM request_log"
        ).fetchall()

    assert rows == [(401, None, None)]
