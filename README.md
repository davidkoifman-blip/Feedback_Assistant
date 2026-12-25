# Feedback Assistant

ИИ-ассистент для Moodle, который помогает преподавателю писать обратную связь по письменным работам студентов.

Проект ИТМО, осень 2026. Репозиторий публичный: [Feedback_Assistant](https://github.com/davidkoifman-blip/Feedback_Assistant).

## О чём проект

Преподаватель загружает формулировку задания, рубрику и работу студента: эссе, отчёт в PDF или DOC, кейс, проектное задание или ответ на открытый вопрос. Агент разбирает текст по критериям и собирает черновик:

- сильные стороны;
- замечания по каждому критерию;
- рекомендации и следующий шаг;
- проект баллов по рубрике.

Итоговый комментарий правит и утверждает преподаватель. Система сама не ставит финальную оценку и сама не отправляет текст студенту.

## Ожидаемый результат MVP

- агент подключается к заданию Moodle или работает через отдельный интерфейс;
- можно загрузить задание, рубрику и работу студента;
- черновик обратной связи собирается по структуре выше;
- комментарий по возможности привязан к фрагменту работы;
- преподаватель может принять, поправить или отклонить черновик;
- баллы по критериям не публикуются в журнал автоматически;
- основной язык — русский, английский желателен;
- есть описание ограничений, защиты данных и принципа human-in-the-loop.

Подробная постановка — в [дизайн-документе](docs/ml_system_design_doc.md).

## Данные и EDA

Для ДЗ2 лежат данные и ноутбук:

- [data/README.md](data/README.md) — что в папках;
- [notebooks/eda_hw2.ipynb](notebooks/eda_hw2.ipynb) — разбор;
- `notebooks/figures/` — графики.

Коротко: есть 8 английских работ с заданием, рубрикой, баллами и фидбэком. Эталон баллов — `checks_parsed`. 27 русских текстов без баллов по критериям; несколько PDF, из которых текст читается. Для первого бейзлайна хватает, для нормального обучения мало.

## Ограничения

- в языковую модель не передаются персональные данные студентов;
- для разработки используются обезличенные работы и тестовые рубрики;
- есть легаси-прототип 2025 года, от него отталкиваемся.

## Как устроен репозиторий

```text
.
├── src/feedback_assistant/   # сервис инференса (ДЗ4)
│   ├── api.py                # FastAPI: ручки /v1/reviews, /health, /ready, /metrics
│   ├── jobs.py               # очередь, воркеры LLM, хранилище SQLite
│   ├── llm.py                # клиент OpenAI-совместимого API и заглушка для нагрузки
│   ├── pii.py                # маскировка личных данных до запроса к модели
│   ├── extract.py            # текст из PDF, TXT, MD
│   └── review_model.py       # промпт, схема ответа, парсер (из ДЗ3)
├── tests/                    # pytest на сервис
├── loadtest/                 # нагрузочный тест, результаты и графики
├── experiments/hw3/          # бейзлайн и основная модель (ДЗ3)
├── notebooks/                # EDA (ДЗ2)
├── data/                     # обезличенные данные
├── docs/ml_system_design_doc.md
├── Dockerfile, docker-compose.yml
└── pyproject.toml
```

## Сервис инференса

Преподаватель (или интерфейс) отправляет задание, критерии и работу. Сервис сразу отвечает `202` с id, а черновик готовит воркер в фоне. Оценку в Moodle сервис не отправляет.

Запуск локально с реальной моделью (ключ в `.env`, переменная `GROQ_API_KEY` или `LLM_API_KEY`):

```bash
LLM_BACKEND=groq uvicorn feedback_assistant.api:app --port 8000
```

Без ключа, с заглушкой вместо модели (для разработки и нагрузки):

```bash
LLM_BACKEND=mock uvicorn feedback_assistant.api:app --port 8000
```

Документация ручек: http://localhost:8000/docs. Пример запроса:

```bash
curl -s -X POST localhost:8000/v1/reviews -H 'Content-Type: application/json' -d '{"task": "Write a 250-word essay on renewable energy.", "criteria": [{"text": "The text is relevant to the task", "max_points": 1}], "answer": "Renewable energy is ...", "language": "en"}'
```

Потом `GET /v1/reviews/{id}` до статуса `done` и `POST /v1/reviews/{id}/decision` с `accepted`, `edited` или `rejected`. Файл загружается через `POST /v1/reviews/upload` (multipart: `file`, `task`, `criteria` в JSON).

В Docker:

```bash
docker compose up --build
```

Настройки — переменные окружения из `src/feedback_assistant/config.py`: `LLM_BACKEND`, `LLM_BASE_URL`, `LLM_MODEL`, `WORKERS`, `QUEUE_MAX` и лимиты на размер текста.

Тесты:

```bash
pytest
```

Нагрузочный тест: [loadtest/README.md](loadtest/README.md).

## Установка

Нужен Python 3.11 или новее.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

После `pre-commit install` проверки запускаются сами на `git commit`.

## Линтер и форматтер

В проекте используется [Ruff](https://docs.astral.sh/ruff/): он и проверяет код, и приводит его к одному стилю. Настройки лежат в `pyproject.toml`.

Проверить код:

```bash
ruff check .
```

Поправить то, что можно автоматически:

```bash
ruff check . --fix
```

Отформатировать:

```bash
ruff format .
```

Прогнать все хуки вручную:

```bash
pre-commit run --all-files
```

Если Ruff находит ошибку или неверный формат, коммит не пройдёт, пока файл не исправишь.

## Как сдаём домашние работы

Каждое ДЗ идёт отдельной веткой `hw_n` и pull request в `main`.

```bash
git checkout -b hw_1
git add .
git commit -m "Homework 1: repo setup and design doc"
git push -u origin hw_1
```

В reviewers добавляются ментор и кросс-ревьюеры. В `main` мержим только после ревью.
