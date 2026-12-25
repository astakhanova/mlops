# Семинар 4. Мониторинг прогнозов и GitHub Actions

## Цель

Дополнить Flask-приложение оценки стоимости квартир журналом обращений к API и дашбордом эксплуатационного мониторинга. Настроить автоматический статический анализ и запуск тестов на GitHub. Работа выполняется в отдельной ветке `monitoring-ci`.

Реализация продолжает семинар 3: Flask работает на порте 5500, MLflow — на 5000. Обучение и выбор модели в MLflow не меняются.

## Архитектура

```mermaid
flowchart TD
    U["Пользователь: форма квартиры"] -->|"POST /api/numbers"| F["Flask :5500"]
    F --> V["Проверка токена и признаков"]
    V -->|Корректный запрос| M["Модель: LinReg@champion"]
    R["MLflow Registry :5000"] -->|"Загрузка сохранённой модели"| M
    M --> P["Цена"]
    V -->|Некорректный запрос| E["HTTP 4xx"]
    M -->|Сбой модели| E2["HTTP 5xx"]
    P --> H["after_request: измерение и журнал"]
    E --> H
    E2 --> H
    H --> S[("service/monitoring.db")]
    H -->|HTTP-ответ| U
    S --> D["GET /dashboard"]
    D --> U
```

- `mlflow.db` содержит историю **обучения** и версии моделей.
- `mlartifacts/` содержит обученные модели и их артефакты.
- `service/monitoring.db` содержит историю **использования** модели через Flask.
- `service/monitoring.py` подключает обработчики Flask и строит статистику.
- `service/templates/monitoring_dashboard.html` отображает карточки, диаграмму HTTP-статусов и таблицу запросов.

## Запись истории

Перед обработкой POST-запроса к `/api/numbers` функция `begin_prediction()` запоминает время через `perf_counter()`. После формирования ответа `finish_prediction()` вычисляет прошедшее время и сохраняет запись в SQLite. Учитываются успешные ответы, ошибки входных данных, авторизации и ошибки модели. Запросы к главной странице и самому дашборду не учитываются.

Таблица `request_log` создаётся автоматически при первом запросе к API или дашборду.

| Поле | Смысл |
|---|---|
| id | Порядковый номер записи |
| created_at_utc | Время записи в UTC |
| model_name | Выбранный режим модели, например mlflow_champion |
| area, rooms, floor, total_floors | Числовые характеристики квартиры |
| predicted_price | Предсказанная цена в рублях либо NULL при ошибке |
| status_code | Код HTTP-ответа |
| duration_ms | Время обработки внутри Flask, мс |

Токены и произвольный текст не сохраняются. У запросов с HTTP 401/403 входные характеристики не журналируются. Имя режима модели является меткой вызываемой функции, а не идентификатором неизменяемой версии Model Registry; при смене champion требуется перезапуск Flask.

## Возможности дашборда

Открывается по адресу `http://127.0.0.1:5500/dashboard`.

- Фильтры «Всё время» и «Последние 24 часа».
- Число запросов, ошибок и доля успешных ответов (HTTP 2xx).
- Средняя стоимость успешных прогнозов.
- Среднее время ответа и **p95** — 95-й процентиль времени обработки.
- Распределение HTTP-кодов: 200, 400, 401, 500 и др.
- Последние 100 записей; агрегаты рассчитываются по всем записям выбранного периода.

p95 вычисляется по правилу ближайшего ранга: время в отсортированном списке на позиции ceil(0,95 × N). Например, для пяти запросов 10, 15, 20, 25, 100 мс p95 равен 100 мс. При малом числе запросов показатель нестабилен. Время измеряется до записи журнала и не включает клиентскую сетевую задержку. Первый запрос к champion может быть медленным из-за загрузки модели.

Высокая доля HTTP 200 характеризует работоспособность API, **не точность прогноза стоимости**. Для оценки качества предсказаний нужны фактические цены и метрики MAE/RMSE/MAPE/R².

## Локальный запуск (Windows PowerShell)

Команды выполнять в корне проекта. При необходимости остановить только старый Flask (Ctrl+C в его терминале), чтобы освободить порт 5500. MLflow из семинара 3 можно оставить работающим.

### Терминал 1: MLflow (если ещё не запущен)

```powershell
.\venv\Scripts\Activate.ps1
mlflow ui --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

Важно запустить из того же каталога и с тем же хранилищем, где зарегистрирована модель LinReg@champion. Повторное обучение не требуется.

### Терминал 2: Flask

```powershell
.\venv\Scripts\Activate.ps1
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python service/app.py -m mlflow_champion
```

Главная страница: http://127.0.0.1:5500. Дашборд: http://127.0.0.1:5500/dashboard.

Можно запустить `python service/app.py -m baseline_const` вместо champion, если MLflow временно недоступен. Baseline возвращает 10 млн руб. на любой корректный запрос. Для демонстрации реальной модели предпочтителен champion.

### Терминал 3: проверки

```powershell
.\venv\Scripts\Activate.ps1
python -m pip install pytest==9.2.0 ruff==0.17.8
python -m ruff check .
$env:MODEL_NAME = "baseline_const"
python -m pytest -v
```

Добавлен один интеграционный тест `tests/test_monitoring.py::test_prediction_requests_appear_on_dashboard`.
Он отправляет два HTTP-запроса через Flask test_client: корректный (200) и некорректный — этаж превышает этажность дома (400). Временная база создаётся в tmp_path, поэтому реальная история сайта не изменяется. Вместо MLflow применяется baseline_const, а время заменяется контролируемыми значениями 50 и 150 мс. Тест проверяет записи SQLite, среднее время, p95, число запросов, их успешность и отображение в HTML. Он не проверяет статистическую точность Ridge.

Ожидается `All checks passed!` от Ruff и успешное выполнение всех тестов (один новый, плюс ранее существовавшие, если они есть). Если Ruff выявит нарушения в предыдущих семинарах, исправить конкретные строки перед коммитом. Например, при B905 в train.py сделать zip строгим: `zip(FEATURE_COLS, map(float, reg.coef_), strict=True)`.

## Демонстрация и проверка SQLite

Сделать несколько прогнозов с различными параметрами. Чтобы показать HTTP 400, отправить некорректный этаж через PowerShell (подставить учебный токен из конфигурации).

```powershell
$headers = @{ Authorization = "Bearer change_me" }
$ok = @{area=50; rooms=2; floor=3; total_floors=12} | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:5500/api/numbers" -Method Post -Headers $headers -ContentType "application/json" -Body $ok
$bad = @{area=50; rooms=2; floor=13; total_floors=12} | ConvertTo-Json
try {
    Invoke-RestMethod -Uri "http://127.0.0.1:5500/api/numbers" -Method Post -Headers $headers -ContentType "application/json" -Body $bad -ErrorAction Stop
} catch {
    Write-Host "HTTP $([int]$_.Exception.Response.StatusCode)"
}
```

Обновить дашборд. Код 200 должен иметь цену, 400 — прочерк. Проверить строки в DB Browser for SQLite, открыв `service/monitoring.db` в режиме только для чтения. Во вкладке Execute SQL:

```sql
SELECT id, created_at_utc, model_name, status_code, predicted_price,
       ROUND(duration_ms, 1) AS duration_ms
FROM request_log
ORDER BY id DESC;
```

```sql
SELECT status_code, COUNT(*) AS requests
FROM request_log
GROUP BY status_code
ORDER BY status_code;
```

Первый запрос показывает историю, второй — данные диаграммы за всё время.

## GitHub Actions

Workflow `.github/workflows/monitoring-ci.yml` запускается при push в main или monitoring-ci, PR в main и по ручному событию workflow_dispatch.

```mermaid
flowchart LR
    A["Push / Pull Request"] --> B["Checkout + Python 3.12"]
    B --> C["Установка зависимостей"]
    C --> D["Ruff"]
    D --> E["pytest"]
    E --> F["Отчёт JUnit"]
    E -->|"Успешный push в main"| G["Архив проверенного кода"]
```

После прохождения проверок при push в main job package собирает ZIP из файлов, отслеживаемых Git, и публикует его как артефакт GitHub Actions. Это простой шаг непрерывной поставки исходного кода (delivery), а не развёртывание Flask на сервере. Локальные данные, базы, токены и обученные модели не должны быть в Git.

### Коммит и Pull Request

Перед отправкой убедиться, что имя ветки monitoring-ci. Не добавлять рабочие базы, папку venv, .env, Excel и модели. В .gitignore должны быть исключены как минимум `/service/monitoring.db*`, `/mlflow.db*`, `/mlartifacts/`, `/venv/`, `/.env`, `/test-results.xml`.

```powershell
git add service/app.py service/monitoring.py service/templates/monitoring_dashboard.html tests/test_monitoring.py requirements-dev.txt .github/workflows/monitoring-ci.yml monitoring_guide.md .gitignore
git diff --cached --check
git diff --cached --stat
git status
git commit -m "Добавлен мониторинг прогнозов и CI/CD"
git push -u origin monitoring-ci
```

Создать PR в **своём** репозитории: base main, compare monitoring-ci. В Actions открыть Monitoring CI и проверить Ruff and pytest. После зелёных проверок выполнить Merge pull request в main. Ветку monitoring-ci не удалять. После слияния в main также должна пройти сборка архива исходного кода.

## Что показать на защите

1. Flask с прогнозом champion и страница дашборда.
2. Запрос с HTTP 400 и обновление числа ошибок на дашборде.
3. SQLite request_log — реальные числовые параметры, коды и прогнозы.
4. Локальный успешный запуск Ruff и единственного нового интеграционного теста.
5. GitHub Actions: зелёные проверки для PR, а после слияния — артефакт mlops-verified-source.

В результате MLflow отслеживает качество обучения и хранит версии модели, новый дашборд отслеживает эксплуатацию API, GitHub Actions автоматически контролирует изменения кода.
