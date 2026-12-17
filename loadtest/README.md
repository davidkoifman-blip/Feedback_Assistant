# Нагрузочное тестирование (ДЗ4)

Результаты и выводы описаны в дизайн-документе, раздел 4.3.1 ([docs/ml_system_design_doc.md](../docs/ml_system_design_doc.md)). Здесь только как повторить.

## Что тестируем

Узкое место системы это вызов модели у провайдера, и его лимиты (токены в минуту) мы не контролируем. На бесплатном тарифе Groq тест против настоящей модели почти сразу упирается в 8 000 токенов в минуту. Поэтому тест из двух частей:

1. **Сервис с заглушкой модели** (`LLM_BACKEND=mock`). Заглушка отвечает валидным JSON через случайную задержку (лог-нормальное распределение, медиана 3.4 с; столько шёл реальный вызов основной модели в `eval_v6`). Так проверяются очередь, воркеры, SQLite и API при честной длительности одного черновика. Основные прогоны идут в контейнере с ограничением `--cpus 2 --memory 4g`, как у ВМ пилота.
2. **Реальная модель** через Groq. Один прогон при пиковой нагрузке пилота (0.03 работы/с, 10 минут) и один стресс-прогон (0.2 работы/с).

Генератор нагрузки `run_load.py` (asyncio + httpx, один процесс). В запросах 8 настоящих эссе из `data/raw/archive/`. Для пустой ручки `/health` дополнительно используем `ab` (Apache Bench), потому что Python-клиент упирается раньше сервера. После каждого прогона `run_load.py` сохраняет `/metrics` сервиса в поле `metrics_after`: там ошибки вызова модели и попытки с невалидным JSON.

## Сценарии и файлы

| Сценарий | Что делает | Контейнер 2 CPU / 4 ГБ | Без ограничений (ноутбук) |
| --- | --- | --- | --- |
| `health` | GET /health, N параллельных клиентов (`ab`) | `out/vm2_health_ab.txt` | `out/health_ab.txt`, `out/health.json` |
| `closed` | U преподавателей: отправил работу, ждёт черновик (опрос раз в 0.25 с), отправляет следующую | `out/vm2_closed_w8.json` | `out/closed_w8.json` |
| `open` | работы приходят потоком Пуассона с заданной частотой, не дожидаясь ответов (пик перед дедлайном) | `out/vm2_open_w8.json`, `out/vm2_open_w16.json`, `out/vm2_open_w8_q20.json` | `out/open_w8.json`, `out/open_w16.json`, `out/open_w8_q20.json` |
| `open`, Groq | реальная модель | | `out/real_groq_pilot.json` (0.03/с, 2 воркера); `out/real_groq.json` и `out/real_groq_metrics.json` (0.2/с, 8 воркеров) |

## Как повторить

Все прогоны в контейнере (нужен запущенный Docker, около 20 минут):

```bash
bash loadtest/run_docker.sh
```

```bash
python loadtest/plot.py
```

Графики сохраняются в `docs/figures/load_open.png` и `docs/figures/load_closed.png`.

Без контейнера:

```bash
LLM_BACKEND=mock WORKERS=8 QUEUE_MAX=200 DB_PATH=/tmp/lt.sqlite3 uvicorn feedback_assistant.api:app --port 8101 --app-dir src --log-level warning
```

```bash
python loadtest/run_load.py --url http://127.0.0.1:8101 --scenario closed --levels 1,4,8,16,32,64 --duration 30 --out loadtest/out/closed_w8.json
```

Реальная модель (нужен `GROQ_API_KEY` в `.env`):

```bash
LLM_BACKEND=groq WORKERS=2 DB_PATH=/tmp/groq.sqlite3 uvicorn feedback_assistant.api:app --port 8121 --app-dir src --log-level warning
```

```bash
python loadtest/run_load.py --url http://127.0.0.1:8121 --scenario open --levels 0.03 --duration 600 --out loadtest/out/real_groq_pilot.json
```

Стенд: Apple M3 Max, 14 ядер, 36 ГБ, macOS 14.4, Docker Desktop 28.4; Python 3.12, один процесс uvicorn. Генератор нагрузки работает на той же машине.
