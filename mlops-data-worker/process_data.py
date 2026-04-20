import argparse
import boto3
import pandas as pd
import io
import os
from datetime import datetime
import s3fs
import yaml
from sqlalchemy import create_engine, text
import warnings

warnings.filterwarnings('ignore')

def get_boto_client():
    MINIO_ENDPOINT = os.getenv('AWS_S3_ENDPOINT', 'http://minio:9000')
    MINIO_ACCESS_KEY = os.getenv('AWS_ACCESS_KEY_ID', 'minioadmin')
    MINIO_SECRET_KEY = os.getenv('AWS_SECRET_ACCESS_KEY', 'minioadmin')
    return boto3.client(
        's3', endpoint_url=MINIO_ENDPOINT,
        aws_access_key_id=MINIO_ACCESS_KEY,
        aws_secret_access_key=MINIO_SECRET_KEY,
        region_name='us-east-1'
    )

def get_s3fs():
    return s3fs.S3FileSystem(
        key=os.getenv('AWS_ACCESS_KEY_ID', 'minioadmin'),
        secret=os.getenv('AWS_SECRET_ACCESS_KEY', 'minioadmin'),
        client_kwargs={'endpoint_url': os.getenv('AWS_S3_ENDPOINT', 'http://minio:9000')}
    )

def process_raw(contract_key):
    print(f"=== [LAYER RAW] Iniciado: {contract_key} ===")
    s3_client = get_boto_client()
    contract = yaml.safe_load(s3_client.get_object(Bucket='model-contracts', Key=contract_key)['Body'].read())
    
    landing_bucket = contract['data']['bucket']
    file_name = contract['data']['file_name']
    
    df = pd.read_csv(io.BytesIO(s3_client.get_object(Bucket=landing_bucket, Key=file_name)['Body'].read()))
    table_name = file_name.replace('.csv', '')
    s3_path = f"s3://raw/{table_name}/{table_name}_data.parquet"
    
    df.to_parquet(s3_path, filesystem=get_s3fs(), index=False)
    
    trino_engine = create_engine('trino://jovyan@trino:8080/minio')
    with trino_engine.connect() as con:
        con.execute(text("CREATE SCHEMA IF NOT EXISTS minio.raw WITH (location = 's3://raw/')"))
        df.to_sql(table_name, con=trino_engine, schema='raw', if_exists='replace', index=False, method='multi', chunksize=1000)

def process_trusted(contract_key):
    print(f"=== [LAYER TRUSTED] Iniciado: {contract_key} ===")
    s3_client = get_boto_client()
    contract = yaml.safe_load(s3_client.get_object(Bucket='model-contracts', Key=contract_key)['Body'].read())
    
    # PADRONIZAÇÃO: Nome da tabela/pasta baseado no NOME DO CONTRATO
    table_folder = contract_key.replace('.yaml', '').replace('-', '_')
    raw_table_name = contract['data']['file_name'].replace('.csv', '')
    
    trino_engine = create_engine('trino://jovyan@trino:8080/minio')
    query = f"SELECT * FROM minio.raw.{raw_table_name}"
    df = pd.read_sql(query, con=trino_engine)
    
    # Tipagem Dinâmica
    schema_types = {}
    type_mapping = {'categorical': 'string', 'int': 'Int64', 'float': 'float64'}
    for feature in contract.get('features', []):
        schema_types[feature['name']] = type_mapping.get(feature['dtype'], 'string')
            
    target_col = contract.get('label', {}).get('column')
    if target_col:
        is_reg = contract.get('problem', {}).get('type') == 'regression'
        schema_types[target_col] = 'float64' if is_reg else 'string'

    for col, p_type in schema_types.items():
        if col in df.columns:
            df[col] = df[col].astype(p_type)

    df = df.dropna(subset=[target_col]) if target_col in df.columns else df.dropna()
    
    # Salvando com o nome padronizado pelo contrato
    s3_path = f"s3://trusted/{table_folder}/{table_folder}_trusted.parquet"
    df['ingestion_date'] = datetime.now()
    
    df.to_parquet(s3_path, filesystem=get_s3fs(), index=False)
    
    with trino_engine.connect() as con:
        con.execute(text("CREATE SCHEMA IF NOT EXISTS minio.trusted WITH (location = 's3://trusted/')"))
        df.to_sql(table_folder, con=trino_engine, schema='trusted', if_exists='replace', index=False, method='multi')
    print(f"Sucesso: Dados na Trusted em {s3_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--contract', type=str, required=True)
    parser.add_argument('--layer', type=str, choices=['raw', 'trusted'], required=True)
    args = parser.parse_args()
    
    if args.layer == 'raw': process_raw(args.contract)
    elif args.layer == 'trusted': process_trusted(args.contract)