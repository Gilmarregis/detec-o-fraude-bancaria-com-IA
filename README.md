# Sistema de Detecção de Fraude Bancária com IA 🚀

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5.0-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-green)
![Flask](https://img.shields.io/badge/Flask-3.0.3-red)
![Pandas](https://img.shields.io/badge/Pandas-2.2.2-purple)
![NumPy](https://img.shields.io/badge/NumPy-1.26.4-yellow)
![License](https://img.shields.io/badge/License-MIT-brightgreen)

##  Visão Geral do Projeto

Este projeto implementa um sistema de ponta a ponta para detecção de fraudes bancárias utilizando Inteligência Artificial. O sistema é capaz de gerar dados sintéticos, pré-processar e extrair características relevantes, treinar um modelo de Machine Learning e expor uma API para previsões em tempo real.

## Estrutura do Projeto

## Pacotes Instalados

| Pacote           | Versão   | Descrição                                                                 |
| ---------------- | -------- | ------------------------------------------------------------------------- |
| `numpy`          | `1.26.4` | Biblioteca fundamental para computação científica com Python.             |
| `pandas`         | `2.2.2`  | Ferramenta de análise e manipulação de dados de alto desempenho.          |
| `scikit-learn`   | `1.5.0`  | Ferramentas simples e eficientes para mineração e análise de dados.       |
| `xgboost`        | `2.0.3`  | Biblioteca de gradient boosting otimizada, distribuída e de alto desempenho. |
| `lightgbm`       | `4.3.0`  | Framework de gradient boosting que usa algoritmos baseados em árvores.    |
| `matplotlib`     | `3.9.0`  | Biblioteca de plotagem 2D para criar visualizações estáticas e interativas. |
| `seaborn`        | `0.13.2` | Biblioteca de visualização de dados baseada em matplotlib.                |
| `imbalanced-learn`| `0.12.3`| Oferece técnicas para lidar com conjuntos de dados desbalanceados.        |
| `shap`           | `0.45.1` | Abordagem para explicar a saída de qualquer modelo de machine learning.   |
| `flask`          | `3.0.3`  | Microframework para desenvolvimento de aplicações web em Python.          |
| `joblib`         | `1.4.2`  | Ferramentas para fornecer pipeline leve em Python.                        |

## Descrição do Código

- **`src/data/generate_synthetic_data.py`**: Gera dados sintéticos de transações bancárias para treinamento e teste.
- **`src/features/feature_engineering.py`**: Cria novas features a partir dos dados brutos para melhorar o desempenho do modelo.
- **`src/preprocessing/preprocess.py`**: Realiza a limpeza e o pré-processamento dos dados.
- **`src/models/fraud_detector.py`**: Define a classe `FraudDetector` para treinar e avaliar diferentes modelos de classificação.
- **`src/train_pipeline.py`**: Orquestra todo o fluxo de treinamento, desde a geração de dados até o salvamento do modelo treinado.
- **`src/app.py`**: Expõe uma API RESTful com Flask para realizar previsões de fraude em tempo real.

## Instruções de Execução

### 1. Instalação

Clone o repositório e instale as dependências:

```bash
pip install -r requirements.txt
```

### 2. Treinamento do Modelo

Para treinar o modelo, execute o pipeline de treinamento. Você pode optar por gerar novos dados sintéticos definindo `--generate-data` como `True`.

```bash
python src/train_pipeline.py --generate-data True
```

### 3. Execução da API

Após o treinamento, inicie a API Flask:

```bash
python src/app.py
```

A API estará disponível em `http://127.0.0.1:5000`.

### 4. Testando a API

Envie uma requisição POST para o endpoint `/predict` com os dados da transação em formato JSON:

```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '{
    "transaction_id": "a1b2c3d4",
    "client_id": 1001,
    "transaction_time": "2023-10-27T10:00:00Z",
    "transaction_value": 150.75,
    "location": "São Paulo, SP",
    "device_type": "Mobile",
    "ip_address": "192.168.1.10"
}'
```