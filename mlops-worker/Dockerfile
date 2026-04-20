# Alinhado com a versão do Python 3.12 do seu Airflow
FROM python:3.12-slim

WORKDIR /app

# Instalação de todas as dependências necessárias
# O setuptools é essencial para resolver o erro do 'pkg_resources'
RUN pip install --no-cache-dir \
    setuptools \
    boto3 \
    mlflow==2.11.3 \
    scikit-learn \
    pyyaml \
    pandas \
    pyarrow \
    s3fs \
    fastparquet \
    evidently==0.4.38

# Copia os scripts de treinamento e monitoramento para esta imagem
COPY train.py .
COPY drift_monitor.py .

# O CMD permite que a DAG sobrescreva o comando para rodar o train.py ou o drift_monitor.py
CMD ["python", "train.py"]
