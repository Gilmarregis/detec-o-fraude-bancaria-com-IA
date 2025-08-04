import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

def load_data(filepath):
    """Carrega os dados do arquivo CSV."""
    return pd.read_csv(filepath)

def clean_data(df):
    """Limpa os dados removendo valores nulos e outliers."""
    # Remover linhas com valores nulos
    df_cleaned = df.dropna()
    
    # Detectar e tratar outliers usando IQR
    numeric_cols = df_cleaned.select_dtypes(include=['float64', 'int64']).columns
    for col in numeric_cols:
        Q1 = df_cleaned[col].quantile(0.25)
        Q3 = df_cleaned[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Substituir outliers por limites
        df_cleaned[col] = np.where(df_cleaned[col] < lower_bound, lower_bound, df_cleaned[col])
        df_cleaned[col] = np.where(df_cleaned[col] > upper_bound, upper_bound, df_cleaned[col])
    
    return df_cleaned

def create_preprocessing_pipeline(df):
    """Cria um pipeline de pré-processamento para dados numéricos e categóricos."""
    numeric_features = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    categorical_features = df.select_dtypes(include=['object']).columns.tolist()
    
    # Remover a coluna alvo se estiver presente
    if 'fraude' in numeric_features:
        numeric_features.remove('fraude')
    if 'fraude' in categorical_features:
        categorical_features.remove('fraude')
    
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    return preprocessor

def preprocess_data(input_file, output_dir):
    """Pré-processa os dados e salva o resultado."""
    # Carregar dados
    df = load_data(input_file)
    
    # Limpar dados
    df_cleaned = clean_data(df)
    
    # Separar features e target
    X = df_cleaned.drop('fraude', axis=1) if 'fraude' in df_cleaned.columns else df_cleaned
    y = df_cleaned['fraude'] if 'fraude' in df_cleaned.columns else None
    
    # Criar e ajustar o pipeline de pré-processamento
    preprocessor = create_preprocessing_pipeline(X)
    
    # Salvar o pipeline para uso futuro
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(preprocessor, os.path.join(output_dir, 'preprocessor.pkl'))
    
    # Transformar os dados
    X_processed = preprocessor.fit_transform(X)
    
    # Salvar os dados processados
    if y is not None:
        # Salvar dados de treino com target
        np.save(os.path.join(output_dir, 'X_processed.npy'), X_processed)
        np.save(os.path.join(output_dir, 'y.npy'), y.values)
        
        # Salvar também os nomes das colunas originais para referência
        with open(os.path.join(output_dir, 'feature_names.txt'), 'w') as f:
            f.write('\n'.join(X.columns))
    
    return X_processed, y, preprocessor

if __name__ == "__main__":
    # Exemplo de uso
    input_file = "../../data/raw/transacoes_bancarias.csv"
    output_dir = "../../data/processed"
    
    X_processed, y, preprocessor = preprocess_data(input_file, output_dir)
    print(f"Dados processados e salvos em {output_dir}")