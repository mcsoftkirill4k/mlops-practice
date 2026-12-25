# ОРИП. Работа 2
Запускать из api. В архиве ranker.onnx уже рядом с main.py. После клонирования скопировать артефакт первой работы из ../out/ranker.onnx. Проверить SHA-256 по model.sha256.
## Локальная проверка
```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-test.txt
python -m uvicorn main:app
```
Открыть http://127.0.0.1:8000/docs и отправить пример через Try it out, Execute. Повторить с category_id = -1. Во втором терминале из api выполнить .venv/bin/python client_test.py и .venv/bin/python checks.py. После проверки остановить Uvicorn (Ctrl+C).
## Контейнер
```sh
docker build -t avito_api_service:v1.0 .
docker images avito_api_service
docker run -d -p 127.0.0.1:8000:8000 --name avito_lab2 avito_api_service:v1.0
docker ps --filter name=avito_lab2
docker logs avito_lab2
```
После Application startup complete импортировать Avito.postman_collection.json в Postman и выполнить Rank candidate или запустить newman run Avito.postman_collection.json. Для туннеля задать --env-var base=http://127.0.0.1:18000. Проверить docker logs avito_lab2. Очистка после проверки целевого контейнера: docker stop avito_lab2 и docker rm avito_lab2.
## Материалы
evidence содержит протоколы и снимки. report.py собирает PDF на macOS с Times New Roman, Courier New, Pillow и ReportLab. ORIP_REPO_URL задаёт адрес на странице 2. Чтобы восстановить историю из корня распакованного архива, выполнить git clone orip.bundle orip-history. ONNX хранится отдельно от истории.
