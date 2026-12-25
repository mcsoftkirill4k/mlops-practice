# ОРИП. Трекинг экспериментов Avito ML Cup

Ранжирование объявлений в рекомендательной ленте. Модель возвращает вещественный балл, по которому сортируются кандидаты одной ленты.

## Данные и DVC

Исходные данные и слепки признаков хранятся локально. `data-v1` содержит 600 полных лент 22 сентября, `data-v2` добавляет 600 лент 24 сентября. В Git лежат указатели DVC. Если есть копия `orip-avito-dvc-storage`, положите её рядом с репозиторием и запустите `dvc pull`. На чистой машине можно переопределить URI хранилища через `dvc remote modify --local lab-cache url /path/to/storage`.

## Эксперимент на CPU

Понадобятся train-base.parquet из first-level-graph-120k, парные блоки gnn-features-120k и Ricci, замороженная модель control и размеченная таблица Avito validation. Код читает признаки существующего проекта. Он проверяет совпадение ключей, квантирует признаки с border_count=32 и обучает пять вариантов продолжения замороженного CatBoost на одних и тех же 120 000 лентах.

```text
python train.py --avito D:/avito-mlcup-2026 --valid D:/avito-kaggle-full-reputation/valid/part-00000.parquet --out out/fresh --trees 4
```

Для сравнения сохранённых моделей есть replay_checkpoint.py. Основные метрики считаются на полном исходном validation. NDCG сначала считается для каждой ленты, затем усредняется. 22 сентября используется для выбора, 24 сентября для контрольной проверки.

## MLflow

С Mac откройте отдельный Терминал и оставьте туннель запущенным:

```shell
ssh -N -L 15000:127.0.0.1:5000 "$AVITO_SSH_HOST"
```

Задайте AVITO_SSH_HOST как имя SSH-пользователя и адрес своего ПК. В браузере откройте http://127.0.0.1:15000 и найдите эксперимент Avito - ORIP 120k - Residual ablation.

```shell
python record_experiments.py out/fresh --experiment 'Avito - ORIP 120k - Residual ablation'
python export_onnx.py out/fresh/control.cbm --data data/eval/audit.parquet
python inference_onnx.py
python register_model.py RUN_ID out/ranker.onnx
```

В команде экспорта укажите выбранную модель. Для строгого сравнения ONNX подайте весь срез 24 сентября с её признаками. Путь к рабочей базе MLflow, исходные данные, веса моделей и артефакты не входят в публичный Git.

## Проверка в Docker

Скрипт audit_duckdb.py читает срез из Parquet, сравнивает CatBoost и ONNX Runtime
и записывает метрики в таблицу verification файла DuckDB. Список дат можно
передать в JSON с колонками feed_id и date. На DVC-срезе даты уже отобраны.

```powershell
python -m pip install duckdb==1.4.4
dvc pull
python audit_duckdb.py --data data/eval/audit.parquet
```

После запуска Docker Desktop с Linux-движком тот же тест из корня проекта:

```powershell
docker build -f Dockerfile.audit -t orip-avito-audit .
docker run --rm --mount "type=bind,source=${PWD},target=/lab" orip-avito-audit --data data/eval/audit.parquet --database out/docker-validation.duckdb
```

DuckDB хранит результаты проверки. Подключение MLflow к его рабочей базе
настраивается отдельно. Поддерживаемые базы перечислены
[в документации MLflow](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/).

Публичная ONNX-модель для API находится в ../lab-02-fastapi-docker/ranker.onnx. Датасет и DVC-кэш не публикуются.
