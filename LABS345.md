# ОРИП 3, 4, 5
История доступна через git clone orip.bundle orip-history из распакованного архива.
Команды предполагают Python 3.11 и запуск из корня проекта. Для каждой работы можно использовать отдельное окружение.
## ЛР 3
```sh
python -m pip install -r lab-02-fastapi-docker/requirements.txt pytest httpx flake8
python -m flake8 lab-02-fastapi-docker lab-03-cicd-kubernetes --exclude=.venv --select=E9,F63,F7,F82
python -m pytest -q lab-03-cicd-kubernetes/test_main.py
(cd lab-02-fastapi-docker && shasum -a 256 -c model.sha256)
IMAGE=$(awk '/image: avito:/{print $2}' lab-03-cicd-kubernetes/deployment.yaml)
docker build -t "$IMAGE" lab-02-fastapi-docker
minikube start --driver=docker
minikube image load "$IMAGE"
kubectl --context minikube create namespace orip-lab3
kubectl --context minikube -n orip-lab3 apply -f lab-03-cicd-kubernetes/deployment.yaml -f lab-03-cicd-kubernetes/service.yaml
kubectl --context minikube -n orip-lab3 get pods,svc
kubectl --context minikube -n orip-lab3 port-forward svc/avito 31234:8000
```
Открыть http://127.0.0.1:31234/docs. Проверка отката только на учебном развёртывании из второго терминала:
```sh
kubectl --context minikube -n orip-lab3 rollout restart deployment/avito
kubectl --context minikube -n orip-lab3 rollout status deployment/avito
kubectl --context minikube -n orip-lab3 patch deployment avito --type strategic -p '{"spec":{"template":{"spec":{"containers":[{"name":"api","image":"avito:missing-orip","imagePullPolicy":"Never"}]}}}}'
kubectl --context minikube -n orip-lab3 get pods
kubectl --context minikube -n orip-lab3 rollout undo deployment/avito
kubectl --context minikube -n orip-lab3 rollout status deployment/avito
kubectl --context minikube -n orip-lab3 rollout history deployment/avito
```
В GitHub Actions задать секреты DOCKERHUB_USERNAME и DOCKERHUB_TOKEN. Публикация запускается при push в main. Для облачного образа отдельно изменить имя и тег в lab-03-cicd-kubernetes/deployment.yaml. Текущие манифесты ссылаются на проверенную локальную версию.
## ЛР 4
Сначала собрать базовый образ ЛР 3. В архиве три выборки npy уже подготовлены, для пересборки нужны файлы data/eval из ЛР 1, duckdb и onnxruntime. Команды для macOS/Linux:
```sh
cd lab-04-monitoring-drift
python -m pip install -r requirements.txt
export GF_PASS=$(openssl rand -hex 20)
docker compose -p orip4 up -d --build
MODE=normal locust --autostart --autoquit 2 --web-host 127.0.0.1 -u 50 -r 5 -t 165s --host=http://127.0.0.1:18004
MODE=current locust --autostart --autoquit 2 --web-host 127.0.0.1 -u 50 -r 5 -t 145s --host=http://127.0.0.1:18004
python drift_detector.py
```
Grafana http://127.0.0.1:3000/d/orip4/avito, Prometheus http://127.0.0.1:9090/targets. По завершении docker compose -p orip4 down.
## ЛР 5
На ПК использовался каталог D:\orip5models и отдельный сервер на 127.0.0.1:11435. Чтобы использовать уже загруженные веса, при запуске ollama serve установить OLLAMA_MODELS в этот каталог и OLLAMA_HOST=127.0.0.1:11435. Для клиента установить OLLAMA_URL=http://127.0.0.1:11435 и при необходимости пробросить этот порт по SSH. Стандартный новый запуск на одной машине с запущенной Ollama:
```sh
cd lab-05-ollama-streamlit
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama create mlops-bot -f Modelfile
ollama list
ollama run mlops-bot "Назови три команды Linux"
python -m pip install -r requirements.txt
python benchmark.py
python -m streamlit run app.py --server.address=127.0.0.1
```
Открыть http://127.0.0.1:8501. Генератор reports345.py запускается из корня с аргументами 3 4 5 после установки python-docx и Pillow. ORIP_REPO_URL задаёт адрес репозитория в отчётах.
