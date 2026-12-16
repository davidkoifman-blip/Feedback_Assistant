# Нагрузочное тестирование (ДЗ4)

Результаты и выводы — в дизайн-документе, раздел 4.3 ([docs/ml_system_design_doc.md](../docs/ml_system_design_doc.md)). Здесь — как повторить.

## Что тестируем

Узкое место системы — вызов LLM у провайдера. Его лимиты (токены в минуту) мы не контролируем, и на бесплатном тарифе Groq гонять нагрузку против настоящей модели бессмысленно: тест упрётся в 8000 токенов в минуту за первые секунды. Поэтому тест разделён на две части:

1. **Сервис с заглушкой модели** (`LLM_BACKEND=mock`). Заглушка отвечает валидным JSON через случайную задержку (лог-нормальное распределение, медиана 3.4 с: столько занял реальный вызов основной модели в `eval_v6`). Так проверяются очередь, воркеры, SQLite и API при честной длительности одного черновика.
2. **Реальная модель** — несколько работ одновременно через Groq (`real_groq.json`; счётчики сервиса после прогона — ошибки вызова модели и попытки с невалидным JSON — в `real_groq_metrics.json`): видно, как влияет лимит провайдера.

Генератор нагрузки — `run_load.py` (asyncio + httpx, один процесс), тела запросов — 8 настоящих эссе из `data/raw/archive/`. Для голой ручки `/health` дополнительно используется `ab` (Apache Bench): Python-клиент сам становится узким местом раньше сервера.

## Сценарии

| Сценарий | Что делает | Файл |
| --- | --- | --- |
| `health` | GET /health, N параллельных клиентов | `out/health.json`, `out/health_ab.txt` |
| `closed` | U преподавателей: отправил работу → ждёт черновик (опрос каждые 0.25 с) → следующая | `out/closed_w8.json` |
| `open` | работы приходят потоком Пуассона с заданной частотой, независимо от ответов (пик перед дедлайном) | `out/open_w8.json`, `out/open_w16.json`, `out/open_w8_q20.json` |

## Как повторить

```bash
LLM_BACKEND=mock WORKERS=8 QUEUE_MAX=200 DB_PATH=/tmp/lt.sqlite3 \
  uvicorn feedback_assistant.api:app --port 8101 --log-level warning
```

В другом терминале:

```bash
python loadtest/run_load.py --url http://127.0.0.1:8101 --scenario closed --levels 1,4,8,16,32,64 --duration 30 --out loadtest/out/closed_w8.json
python loadtest/run_load.py --url http://127.0.0.1:8101 --scenario open --levels 0.5,1,2,3,4 --duration 30 --out loadtest/out/open_w8.json
ab -n 20000 -c 50 http://127.0.0.1:8101/health
python loadtest/plot.py
```

Графики сохраняются в `docs/figures/load_open.png` и `docs/figures/load_closed.png`.

Стенд: Apple M3 Max, 14 ядер, 36 ГБ, macOS 14.4; один процесс uvicorn, Python 3.12; генератор нагрузки на той же машине.
