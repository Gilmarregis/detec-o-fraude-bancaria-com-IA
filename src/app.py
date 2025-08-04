from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os
import json
from datetime import datetime

app = Flask(__name__)

# Carregar modelo e preprocessador
MODEL_PATH = '../models/fraud_detector.pkl'
PREPROCESSOR_PATH = '../data/processed/preprocessor.pkl'

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'ok'})

@app.route('/predict', methods=['POST'])
def predict_fraud():
    try:
        # Obter dados da requisição
        data = request.json
        
        # Validar dados
        required_fields = ['cliente_id', 'valor', 'timestamp', 'localizacao']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Campo obrigatório ausente: {field}'}), 400
        
        # Converter para DataFrame
        df = pd.DataFrame([data])
        
        # Pré-processar os dados
        preprocessed_data = preprocess_transaction(df)
        
        # Fazer previsão
        model = joblib.load(MODEL_PATH)
        fraud_probability = model.predict_proba(preprocessed_data)[0]
        
        # Definir limiar de fraude
        is_fraud = bool(fraud_probability > 0.7)  # Limiar ajustável
        
        # Preparar resposta
        response = {
            'transaction_id': data.get('transaction_id', 'unknown'),
            'fraud_probability': float(fraud_probability),
            'is_fraud': is_fraud,
            'risk_level': get_risk_level(fraud_probability),
            'timestamp': datetime.now().isoformat()
        }
        
        # Registrar a previsão para análise posterior
        log_prediction(data, response)
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def preprocess_transaction(df):
    """Pré-processa uma transação para previsão."""
    # Carregar preprocessador
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    
    # Aplicar pré-processamento
    # Nota: Isso assume que o preprocessador foi treinado com as mesmas colunas
    return preprocessor.transform(df)

def get_risk_level(probability):
    """Converte a probabilidade de fraude em um nível de risco."""
    if probability < 0.3:
        return 'baixo'
    elif probability < 0.7:
        return 'médio'
    else:
        return 'alto'

def log_prediction(input_data, prediction):
    """Registra a previsão para análise posterior."""
    log_dir = '../logs'
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, f"predictions_{datetime.now().strftime('%Y%m%d')}.jsonl")
    
    log_entry = {
        'input': input_data,
        'prediction': prediction,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(log_file, 'a') as f:
        f.write(json.dumps(log_entry) + '\n')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)