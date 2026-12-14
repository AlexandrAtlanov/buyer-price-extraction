# Структура проекта

## Предсказание

Запускайте команды из корня репозитория. [Формат CSV и расположение весов](inference.md).

| Команда | Что выполняется |
|---|---|
| `python -m src.demo` | [Демо](../src/demo.py) оценивает числовое правило на синтетических примерах. |
| `python -m src.predict baseline dialogs.csv prices.csv` | [Числовое правило](../src/baseline.py) выбирает максимальную распознанную сумму покупателя. |
| `python -m src.predict K dialogs.csv k.csv` | [Инференс](../src/inference.py) усредняет логиты пяти моделей. Для M2 замените `K` на `M2` и укажите другой выходной файл. |

[CLI](../src/predict.py) проверяет входные данные и выбирает алгоритм.
[Работа с CSV](../src/data_io.py) включает проверку ответа перед записью.
[Кодировщик и декодер](../src/rubert_span_inputs.py) связывают токены с исходным текстом.
[Метрика](../src/metrics.py) сравнивает прогнозы с разметкой по `chat_id`.

## Обучение K

[Команда обучения](../src/train_k.py) использует функции разбиения, обучения и калибровки из исследовательских модулей.
Сохранённые результаты прошлых запусков ей не нужны.
[Формат снимков](training.md#продолжение-и-результат) проверяется [при загрузке](../src/k_artifacts.py).

## Исследовательский код

Для повторения [экспериментов](experiments.md) нужны закрытые данные и сохранённые артефакты.
Демо и предсказание работают без импорта исследовательских модулей.

| Задача | Где искать |
|---|---|
| Проверка и разбиение данных | [Аудит](../src/audit.py), [разбиение dev](../src/dev_split.py), [восстановление разбиения](../src/restore_split.py) |
| Обучение | [Модели C](../src/experiment_rumodernbert_span_multiseed.py), [фолды K](../src/rumodernbert_kfold_train.py) |
| Оценка | [Калибровка K](../src/rumodernbert_kfold_calibration.py), [валидация K](../src/experiment_kl_val.py), [сравнение M2 с C и K](../experiments/experiment_m2.py) |
| Ранние подходы | `src/candidates_*.py`, `src/context_*.py`, `src/experiment_rubert_*.py` |
| Подготовка исторических отправок | `src/make_*submission.py` |

В `experiments/` вынесены две конечные точки запуска. В старых командах замените
`src.experiment_m2` на `experiments.experiment_m2` и
`src.experiment_rumodernbert_span_scheduler_ensemble` на
[`experiments.experiment_rumodernbert_span_scheduler_ensemble`](../experiments/experiment_rumodernbert_span_scheduler_ensemble.py).
Для предсказания M2 используйте `src.predict`.

Остальные эксперименты используют общие модули в `src/`.
[Проверка калибровки](../src/experiment_rumodernbert_span_threshold.py) читает исходники по фиксированным путям.
[Протокол K](../src/experiment_rumodernbert_span_kfold.py) сохраняет их контрольные суммы.
[Конфигурацию ModernBERT](../configs/modernbert.json) читает модуль валидации.
Для предсказания конфигурация загружается из каталога каждого снимка.

## Проверка

`python -B -S -m unittest discover -s tests -q` запускает тесты без сторонних пакетов.
[Тесты инференса](../tests/test_inference.py) сверяют параметры и округление FP32 с исследовательским кодом.
