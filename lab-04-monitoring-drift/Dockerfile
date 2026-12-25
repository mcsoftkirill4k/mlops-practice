ARG BASE_IMAGE=avito-local:lab2
FROM ${BASE_IMAGE}
USER root
RUN pip install --no-cache-dir prometheus-client==0.22.1
COPY main.py /app/
USER 10001:10001
