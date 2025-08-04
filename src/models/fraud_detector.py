import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve, average_precision_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib.pyplot as plt
import seaborn as sns
import shap

class FraudDetector:
    def __init__(self, model_type='xgboost', random_state=42):
        """Inicializa o detector de fraude com o tipo de modelo especificado."""
        self.random_state = random_state
        self.model_type = model_type
        self.model = None
        self.feature_names = None
        self.preprocessor = None
        
        # Definir o modelo base de acordo com o tipo
        if model_type == 'random_forest':
            self.base_model = RandomForestClassifier(random_state=random_state)
        elif model_type == 'xgboost':
            self.base_model = XGBClassifier(random_state=random_state, use_label_encoder=False, eval_metric='logloss')
        elif model_type == 'lightgbm':
            self.base_model = LGBMClassifier(random_state=random_state)
        else:
            raise ValueError(f"Tipo de modelo não suportado: {model_type}")
    
    def load_preprocessor(self, preprocessor_path):
        """Carrega o preprocessador treinado."""
        self.preprocessor = joblib.load(preprocessor_path)
        return self
    
    def set_feature_names(self, feature_names):
        """Define os nomes das features para interpretabilidade."""
        self.feature_names = feature_names
        return self
    
    def _get_param_grid(self):
        """Retorna o grid de parâmetros para otimização de hiperparâmetros."""
        if self.model_type == 'random_forest':
            return {
                'model__n_estimators': [100, 200, 300],
                'model__max_depth': [None, 10, 20, 30],
                'model__min_samples_split': [2, 5, 10],
                'model__min_samples_leaf': [1, 2, 4],
                'model__class_weight': [None, 'balanced']
            }
        elif self.model_type == 'xgboost':
            return {
                'model__n_estimators': [100, 200, 300],
                'model__max_depth': [3, 5, 7, 9],
                'model__learning_rate': [0.01, 0.05, 0.1],
                'model__subsample': [0.8, 0.9, 1.0],
                'model__colsample_bytree': [0.8, 0.9, 1.0],
                'model__scale_pos_weight': [1, 5, 10, 50]  # Para lidar com desbalanceamento
            }
        elif self.model_type == 'lightgbm':
            return {
                'model__n_estimators': [100, 200, 300],
                'model__max_depth': [3, 5, 7, 9],
                'model__learning_rate': [0.01, 0.05, 0.1],
                'model__num_leaves': [31, 50, 100],
                'model__subsample': [0.8, 0.9, 1.0],
                'model__colsample_bytree': [0.8, 0.9, 1.0],
                'model__scale_pos_weight': [1, 5, 10, 50]  # Para lidar com desbalanceamento
            }
    
    def train(self, X, y, optimize_hyperparams=True, use_smote=True, test_size=0.2):
        """Treina o modelo de detecção de fraude."""
        # Dividir em conjuntos de treino e teste
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Criar pipeline com SMOTE para lidar com desbalanceamento
        if use_smote:
            pipeline = ImbPipeline([
                ('smote', SMOTE(random_state=self.random_state)),
                ('model', self.base_model)
            ])
        else:
            pipeline = ImbPipeline([
                ('model', self.base_model)
            ])
        
        # Otimizar hiperparâmetros se solicitado
        if optimize_hyperparams:
            param_grid = self._get_param_grid()
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
            
            grid_search = GridSearchCV(
                pipeline, param_grid, cv=cv, scoring='average_precision',
                n_jobs=-1, verbose=1
            )
            
            grid_search.fit(X_train, y_train)
            self.model = grid_search.best_estimator_
            print(f"Melhores parâmetros: {grid_search.best_params_}")
        else:
            self.model = pipeline
            self.model.fit(X_train, y_train)
        
        # Avaliar o modelo
        self._evaluate_model(X_test, y_test)
        
        return self
    
    def _evaluate_model(self, X_test, y_test):
        """Avalia o modelo e imprime métricas."""
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]
        
        # Calcular métricas
        print("\nRelatório de Classificação:")
        print(classification_report(y_test, y_pred))
        
        print("\nMatriz de Confusão:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        # ROC AUC e PR AUC
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        
        print(f"\nROC AUC: {roc_auc:.4f}")
        print(f"PR AUC: {pr_auc:.4f}")
        
        # Plotar curva de precisão-recall
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        
        plt.figure(figsize=(10, 6))
        plt.plot(recall, precision, marker='.', label=f'PR AUC: {pr_auc:.4f}')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Curva de Precisão-Recall')
        plt.legend()
        plt.grid(True)
        plt.savefig('../../models/pr_curve.png')
        
        # Plotar matriz de confusão
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Não Fraude', 'Fraude'],
                   yticklabels=['Não Fraude', 'Fraude'])
        plt.xlabel('Previsto')
        plt.ylabel('Real')
        plt.title('Matriz de Confusão')
        plt.savefig('../../models/confusion_matrix.png')
    
    def predict(self, X):
        """Faz previsões com o modelo treinado."""
        if self.model is None:
            raise ValueError("O modelo não foi treinado. Chame o método 'train' primeiro.")
        
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Retorna as probabilidades de fraude."""
        if self.model is None:
            raise ValueError("O modelo não foi treinado. Chame o método 'train' primeiro.")
        
        return self.model.predict_proba(X)[:, 1]
    
    def explain_predictions(self, X, output_dir='../../models'):
        """Gera explicações para as previsões usando SHAP."""
        if self.model is None:
            raise ValueError("O modelo não foi treinado. Chame o método 'train' primeiro.")
        
        # Extrair o modelo real do pipeline
        if hasattr(self.model, 'named_steps'):
            model = self.model.named_steps['model']
        else:
            model = self.model
        
        # Criar o explainer SHAP apropriado para o tipo de modelo
        if self.model_type in ['xgboost', 'lightgbm']:
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.Explainer(model)
        
        # Calcular valores SHAP
        shap_values = explainer.shap_values(X)
        
        # Para modelos de árvore com saída de classe binária
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_values = shap_values[1]  # Valores para a classe positiva (fraude)
        
        # Plotar resumo SHAP
        plt.figure(figsize=(12, 8))
        feature_names = self.feature_names if self.feature_names is not None else [f"feature_{i}" for i in range(X.shape[1])]
        shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
        plt.title('Importância das Features (SHAP)')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'shap_summary.png'))
        
        # Plotar dependência para as top 3 features
        if self.feature_names is not None:
            shap_sum = np.abs(shap_values).mean(axis=0)
            top_indices = np.argsort(shap_sum)[-3:]
            
            for i, idx in enumerate(top_indices):
                plt.figure(figsize=(10, 6))
                shap.dependence_plot(idx, shap_values, X, feature_names=feature_names, show=False)
                plt.title(f'Gráfico de Dependência: {feature_names[idx]}')
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f'shap_dependence_{i+1}.png'))
        
        return shap_values
    
    def save_model(self, model_path):
        """Salva o modelo treinado."""
        if self.model is None:
            raise ValueError("O modelo não foi treinado. Chame o método 'train' primeiro.")
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(self.model, model_path)
        print(f"Modelo salvo em {model_path}")
        
        return self
    
    def load_model(self, model_path):
        """Carrega um modelo treinado."""
        self.model = joblib.load(model_path)
        print(f"Modelo carregado de {model_path}")
        
        return self

def train_fraud_detector(X_path, y_path, model_type='xgboost', model_output_path='../../models/fraud_detector.pkl'):
    """Função auxiliar para treinar o detector de fraude a partir de arquivos."""
    # Carregar dados
    X = np.load(X_path)
    y = np.load(y_path)
    
    # Carregar nomes das features se disponíveis
    feature_names = None
    feature_names_path = os.path.join(os.path.dirname(X_path), 'feature_names.txt')
    if os.path.exists(feature_names_path):
        with open(feature_names_path, 'r') as f:
            feature_names = f.read().splitlines()
    
    # Criar e treinar o detector
    detector = FraudDetector(model_type=model_type)
    
    if feature_names:
        detector.set_feature_names(feature_names)
    
    detector.train(X, y, optimize_hyperparams=True)
    detector.save_model(model_output_path)
    
    # Gerar explicações
    detector.explain_predictions(X[:100])  # Usar uma amostra para explicações
    
    return detector

if __name__ == "__main__":
    # Exemplo de uso
    X_path = "../../data/processed/X_processed.npy"
    y_path = "../../data/processed/y.npy"
    model_output_path = "../../models/fraud_detector.pkl"
    
    detector = train_fraud_detector(X_path, y_path, model_type='xgboost', model_output_path=model_output_path)