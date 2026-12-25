FROM avito:f02496bbc4642ac9cee2e47376c3b086d84f7f3c
USER root
RUN pip install --no-cache-dir prometheus-client==0.22.1
COPY main.py /app/
USER 10001:10001
