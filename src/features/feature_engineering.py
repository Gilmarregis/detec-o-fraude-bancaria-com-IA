import pandas as pd
import numpy as np
from datetime import datetime
import os

def add_time_features(df, timestamp_col):
    """Adiciona features baseadas em tempo a partir de uma coluna de timestamp."""
    # Converter para datetime se necessário
    if not pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    
    # Extrair componentes de tempo
    df['hora_do_dia'] = df[timestamp_col].dt.hour
    df['dia_da_semana'] = df[timestamp_col].dt.dayofweek
    df['dia_do_mes'] = df[timestamp_col].dt.day
    df['mes'] = df[timestamp_col].dt.month
    df['fim_de_semana'] = df['dia_da_semana'].apply(lambda x: 1 if x >= 5 else 0)
    df['periodo_do_dia'] = df['hora_do_dia'].apply(lambda x: 
                                                 'madrugada' if 0 <= x < 6 else
                                                 'manha' if 6 <= x < 12 else
                                                 'tarde' if 12 <= x < 18 else 'noite')
    
    return df

def add_transaction_features(df, user_id_col, amount_col, timestamp_col):
    """Adiciona features baseadas em padrões de transação."""
    # Ordenar por usuário e timestamp
    df = df.sort_values([user_id_col, timestamp_col])
    
    # Calcular estatísticas por usuário
    user_stats = df.groupby(user_id_col)[amount_col].agg(['mean', 'std', 'min', 'max', 'count']).reset_index()
    user_stats.columns = [user_id_col, 'media_valor_usuario', 'std_valor_usuario', 
                         'min_valor_usuario', 'max_valor_usuario', 'contagem_transacoes_usuario']
    
    # Mesclar estatísticas com o dataframe original
    df = pd.merge(df, user_stats, on=user_id_col, how='left')
    
    # Calcular desvio do valor da transação em relação à média do usuário
    df['desvio_media_usuario'] = (df[amount_col] - df['media_valor_usuario']) / df['std_valor_usuario'].replace(0, 1)
    
    # Calcular tempo desde a última transação do usuário
    df['tempo_desde_ultima_transacao'] = df.groupby(user_id_col)[timestamp_col].diff().dt.total_seconds() / 3600  # em horas
    
    # Calcular taxa de transação (transações por dia nos últimos 30 dias)
    # Isso requer um histórico de transações, então é um exemplo simplificado
    
    return df

def add_location_features(df, user_id_col, location_col, timestamp_col):
    """Adiciona features baseadas em localização."""
    # Identificar localizações frequentes por usuário
    user_locations = df.groupby([user_id_col, location_col]).size().reset_index(name='location_count')
    user_total = user_locations.groupby(user_id_col)['location_count'].sum().reset_index(name='total_locations')
    user_locations = pd.merge(user_locations, user_total, on=user_id_col)
    user_locations['location_frequency'] = user_locations['location_count'] / user_locations['total_locations']
    
    # Identificar as 3 localizações mais frequentes para cada usuário
    top_locations = user_locations.sort_values([user_id_col, 'location_frequency'], ascending=[True, False])
    top_locations = top_locations.groupby(user_id_col).head(3)
    
    # Marcar se a transação ocorreu em uma localização frequente
    df = pd.merge(df, top_locations[[user_id_col, location_col, 'location_frequency']], 
                 on=[user_id_col, location_col], how='left')
    df['localizacao_frequente'] = df['location_frequency'].notna().astype(int)
    df['frequencia_localizacao'] = df['location_frequency'].fillna(0)
    df.drop('location_frequency', axis=1, inplace=True)
    
    # Calcular distância/tempo desde a última localização (simplificado)
    df['mudanca_localizacao'] = (df.groupby(user_id_col)[location_col].shift(1) != df[location_col]).astype(int)
    
    return df

def add_behavioral_features(df, user_id_col, device_col=None, ip_col=None):
    """Adiciona features comportamentais."""
    # Diversidade de dispositivos/IPs usados pelo usuário
    if device_col:
        device_counts = df.groupby(user_id_col)[device_col].nunique().reset_index(name='num_dispositivos_distintos')
        df = pd.merge(df, device_counts, on=user_id_col, how='left')
        
        # Verificar se o dispositivo é comum para o usuário
        user_devices = df.groupby([user_id_col, device_col]).size().reset_index(name='device_count')
        user_total = user_devices.groupby(user_id_col)['device_count'].sum().reset_index(name='total_devices')
        user_devices = pd.merge(user_devices, user_total, on=user_id_col)
        user_devices['device_frequency'] = user_devices['device_count'] / user_devices['total_devices']
        
        df = pd.merge(df, user_devices[[user_id_col, device_col, 'device_frequency']], 
                     on=[user_id_col, device_col], how='left')
        df['dispositivo_comum'] = df['device_frequency'] > 0.2  # dispositivo usado em mais de 20% das transações
        df.drop('device_frequency', axis=1, inplace=True)
    
    if ip_col:
        # Similar ao dispositivo, mas para IPs
        ip_counts = df.groupby(user_id_col)[ip_col].nunique().reset_index(name='num_ips_distintos')
        df = pd.merge(df, ip_counts, on=user_id_col, how='left')
    
    return df

def engineer_features(input_file, output_file):
    """Processo completo de engenharia de features."""
    # Carregar dados
    df = pd.read_csv(input_file)
    
    # Aplicar engenharia de features
    # Nota: Ajuste os nomes das colunas conforme necessário para seu dataset
    if 'timestamp' in df.columns:
        df = add_time_features(df, 'timestamp')
    
    if 'cliente_id' in df.columns and 'valor' in df.columns and 'timestamp' in df.columns:
        df = add_transaction_features(df, 'cliente_id', 'valor', 'timestamp')
    
    if 'cliente_id' in df.columns and 'localizacao' in df.columns and 'timestamp' in df.columns:
        df = add_location_features(df, 'cliente_id', 'localizacao', 'timestamp')
    
    if 'cliente_id' in df.columns:
        device_col = 'dispositivo' if 'dispositivo' in df.columns else None
        ip_col = 'ip' if 'ip' in df.columns else None
        df = add_behavioral_features(df, 'cliente_id', device_col, ip_col)
    
    # Salvar o resultado
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    
    return df

if __name__ == "__main__":
    # Exemplo de uso
    input_file = "../../data/raw/transacoes_bancarias.csv"
    output_file = "../../data/processed/transacoes_com_features.csv"
    
    df_with_features = engineer_features(input_file, output_file)
    print(f"Features engenheiradas e salvas em {output_file}")
    print(f"Novas features: {list(set(df_with_features.columns) - set(pd.read_csv(input_file).columns))}")