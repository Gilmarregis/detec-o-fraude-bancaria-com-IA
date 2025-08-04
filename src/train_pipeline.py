import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# Adicionar diretório raiz ao path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Importar módulos do projeto
from src.data.generate_synthetic_data import save_synthetic_data
from src.preprocessing.preprocess import preprocess_data
from src.features.feature_engineering import engineer_features
from src.models.fraud_detector import train_fraud_detector

def run_training_pipeline(generate_new_data=True):
    """Executa o pipeline completo de treinamento."""
    print("\n===== INICIANDO PIPELINE DE TREINAMENTO =====\n")
    start_time = datetime.now()
    
    # Definir caminhos
    raw_data_path = "data/raw/transacoes_bancarias.csv"
    processed_data_path = "data/processed/transacoes_com_features.csv"
    X_processed_path = "data/processed/X_processed.npy"
    y_path = "data/processed/y.npy"
    model_output_path = "models/fraud_detector.pkl"
    
    # 1. Gerar dados sintéticos (opcional)
    if generate_new_data:
        print("\n1. Gerando dados sintéticos...")
        save_synthetic_data(raw_data_path, num_clients=1000, num_transactions=50000, fraud_ratio=0.01)
    else:
        print("\n1. Usando dados existentes...")
    
    # 2. Engenharia de features
    print("\n2. Aplicando engenharia de features...")
    df_with_features = engineer_features(raw_data_path, processed_data_path)
    
    # 3. Pré-processamento
    print("\n3. Pré-processando dados...")
    X_processed, y, preprocessor = preprocess_data(processed_data_path, os.path.dirname(X_processed_path))
    
    # 4. Treinamento do modelo
    print("\n4. Treinando modelo de detecção de fraude...")
    detector = train_fraud_detector(X_processed_path, y_path, model_type='xgboost', model_output_path=model_output_path)
    
    # Calcular tempo total
    end_time = datetime.now()
    duration = end_time - start_time
    
    print(f"\n===== PIPELINE CONCLUÍDO EM {duration} =====\n")
    print(f"Modelo salvo em: {model_output_path}")

if __name__ == "__main__":
    run_training_pipeline(generate_new_data=True)