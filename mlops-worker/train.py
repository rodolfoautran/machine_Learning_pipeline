import argparse
import boto3
import pandas as pd
import io
import mlflow
import mlflow.sklearn
import os
import yaml
import sys
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import f1_score, r2_score
from mlflow.client import MlflowClient

def train_contract(contract_key):
    s3_endpoint = os.environ.get("MLFLOW_S3_ENDPOINT_URL", "http://minio:9000")
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow-server:5000"))

    s3_client = boto3.client(
        's3', endpoint_url=s3_endpoint, region_name='us-east-1',
        aws_access_key_id=os.environ.get('AWS_ACCESS_KEY_ID', 'minioadmin'),
        aws_secret_access_key=os.environ.get('AWS_SECRET_ACCESS_KEY', 'minioadmin')
    )

    print(f"=== [Worker] Iniciando: {contract_key} ===")
    
    try:
        resp = s3_client.get_object(Bucket='model-contracts', Key=contract_key)
        contract = yaml.safe_load(resp['Body'].read())
        
        # Sincronização de caminho com process_data.py
        table_folder = contract_key.replace('.yaml', '').replace('-', '_')
        s3_key = f"{table_folder}/{table_folder}_trusted.parquet"
        
        print(f"Lendo de: s3://trusted/{s3_key}")
        data_resp = s3_client.get_object(Bucket='trusted', Key=s3_key)
        df = pd.read_parquet(io.BytesIO(data_resp['Body'].read()))
        
        # Target Case-Insensitive
        target_raw = contract['label']['column']
        cols_map = {c.lower(): c for c in df.columns}
        target_col = cols_map.get(target_raw.lower())
        
        if not target_col:
            print(f"Erro: Coluna {target_raw} não encontrada. Colunas: {list(df.columns)}")
            sys.exit(1)

        y = df[target_col]
        X = df.drop(target_col, axis=1)

        # Features
        numeric_feats = [f['name'] for f in contract['features'] if f['dtype'] in ['float', 'int']]
        categorical_feats = [f['name'] for f in contract['features'] if f['dtype'] == 'categorical']

        preprocessor = ColumnTransformer(transformers=[
            ('num', Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler())]), numeric_feats),
            ('cat', Pipeline([('i', SimpleImputer(strategy='most_frequent')), ('o', OneHotEncoder(handle_unknown='ignore'))]), categorical_feats)
        ])

        prob_type = contract['problem']['type']
        alg = contract['model']['algorithm']
        params = contract['model']['hyperparameters']

        if prob_type == 'regression':
            if alg == 'decision_tree': clf = DecisionTreeRegressor(**params)
            elif alg == 'random_forest': clf = RandomForestRegressor(**params)
            else: clf = LinearRegression()
            step_name = 'regressor'
        else:
            if alg == 'decision_tree': clf = DecisionTreeClassifier(**params)
            elif alg == 'random_forest': clf = RandomForestClassifier(**params)
            else: clf = LogisticRegression(**params)
            step_name = 'classifier'

        pipeline = Pipeline(steps=[('pre', preprocessor), (step_name, clf)])
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=contract['data']['splits']['test'], random_state=42)

        with mlflow.start_run(run_name=f"Run_{contract['metadata']['version']}") as run:
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)
            target_metric = contract['problem']['target_metric']
            score = r2_score(y_test, preds) if prob_type == 'regression' else f1_score(y_test, preds, average='weighted')

            mlflow.log_metric(target_metric, score)
            mlflow.sklearn.log_model(pipeline, "model")
            
            # Champion vs Challenger
            client = MlflowClient()
            model_name = contract['metadata']['name']
            model_uri = f"runs:/{run.info.run_id}/model"
            model_details = mlflow.register_model(model_uri=model_uri, name=model_name)
            
            try:
                champ = client.get_model_version_by_alias(name=model_name, alias="Champion")
                champ_run = client.get_run(champ.run_id)
                old_score = champ_run.data.metrics.get(target_metric, 0)
                if score >= old_score:
                    client.set_registered_model_alias(name=model_name, alias="Champion", version=model_details.version)
                else:
                    client.set_registered_model_alias(name=model_name, alias="Challenger", version=model_details.version)
            except:
                client.set_registered_model_alias(name=model_name, alias="Champion", version=model_details.version)

    except Exception as e:
        print(f"FALHA: {str(e)}")
        sys.exit(1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--contract', type=str, required=True)
    args = parser.parse_args()
    train_contract(args.contract)
