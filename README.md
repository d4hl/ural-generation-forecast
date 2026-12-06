# Прогноз почасовой генерации ОЭС Урала

Основной результат проекта — ноутбук `ural_generation_forecast.ipynb`. Он загружает CSV, выполняет EDA, обучает модели и сравнивает прогнозы на отложенном периоде. Реализация моделей и анализа находится в `src/time_series/`.

Для установки зависимостей и запуска Jupyter из корня проекта:

```bash
uv sync
.venv/bin/jupyter notebook ural_generation_forecast.ipynb
```

Ноутбук читает `ural_generation_hourly.csv`. Данные ограничены ноябрем 2026.
В репозитории есть скрипт для парсинга новых данных `uv run python download_ural_generation.py`. 
