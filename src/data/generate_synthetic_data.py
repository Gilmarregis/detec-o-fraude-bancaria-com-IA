import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

def generate_synthetic_transactions(num_clients=1000, num_transactions=50000, fraud_ratio=0.01):
    """Gera dados sintéticos de transações bancárias com fraudes."""
    # Definir seed para reprodutibilidade
    np.random.seed(42)
    random.seed(42)
    
    # Gerar IDs de clientes
    client_ids = [f"C{i:06d}" for i in range(1, num_clients + 1)]
    
    # Definir localizações possíveis
    locations = [
        "São Paulo", "Rio de Janeiro", "Belo Horizonte", "Brasília", "Salvador",
        "Recife", "Fortaleza", "Manaus", "Curitiba", "Porto Alegre"
    ]
    
    # Definir tipos de dispositivos
    devices = ["Android", "iOS", "Windows", "MacOS", "Linux"]
    
    # Gerar perfis de clientes (para simular comportamentos consistentes)
    client_profiles = {}
    for client_id in client_ids:
        # Definir localizações frequentes para o cliente
        frequent_locations = random.sample(locations, k=min(3, len(locations)))
        
        # Definir dispositivos frequentes para o cliente
        frequent_devices = random.sample(devices, k=min(2, len(devices)))
        
        # Definir padrão de valor de transação para o cliente
        avg_transaction = random.uniform(50, 2000)
        std_transaction = avg_transaction * random.uniform(0.1, 0.3)
        
        client_profiles[client_id] = {
            'frequent_locations': frequent_locations,
            'frequent_devices': frequent_devices,
            'avg_transaction': avg_transaction,
            'std_transaction': std_transaction
        }
    
    # Gerar transações
    transactions = []
    
    # Data inicial (1 ano atrás)
    start_date = datetime.now() - timedelta(days=365)
    
    # Determinar quais transações serão fraudulentas
    fraud_indices = set(random.sample(range(num_transactions), int(num_transactions * fraud_ratio)))
    
    for i in range(num_transactions):
        # Selecionar cliente aleatório
        client_id = random.choice(client_ids)
        profile = client_profiles[client_id]
        
        # Determinar se esta transação é fraudulenta
        is_fraud = i in fraud_indices
        
        # Gerar timestamp aleatório no último ano
        days_ago = random.randint(0, 364)
        hours_ago = random.randint(0, 23)
        minutes_ago = random.randint(0, 59)
        seconds_ago = random.randint(0, 59)
        timestamp = start_date + timedelta(days=days_ago, hours=hours_ago, minutes=minutes_ago, seconds=seconds_ago)
        
        # Gerar valor da transação
        if is_fraud:
            # Transações fraudulentas tendem a ser diferentes do padrão do cliente
            if random.random() < 0.7:  # 70% das fraudes são valores altos
                value = profile['avg_transaction'] * random.uniform(2, 10)
            else:  # 30% das fraudes são muitas transações pequenas
                value = profile['avg_transaction'] * random.uniform(0.05, 0.2)
        else:
            # Transações normais seguem o padrão do cliente
            value = max(0.01, np.random.normal(profile['avg_transaction'], profile['std_transaction']))
        
        # Arredondar para 2 casas decimais
        value = round(value, 2)
        
        # Gerar localização
        if is_fraud and random.random() < 0.8:  # 80% das fraudes vêm de locais incomuns
            location = random.choice([loc for loc in locations if loc not in profile['frequent_locations']])
        else:
            location = random.choice(profile['frequent_locations'])
        
        # Gerar dispositivo
        if is_fraud and random.random() < 0.7:  # 70% das fraudes vêm de dispositivos incomuns
            device = random.choice([dev for dev in devices if dev not in profile['frequent_devices']])
        else:
            device = random.choice(profile['frequent_devices'])
        
        # Gerar IP (simplificado)
        ip_base = ".".
        ip = f"192.168.{random.randint(0, 255)}.{random.randint(0, 255)}"
        
        # Criar transação
        transaction = {
            'transaction_id': f"T{i:08d}",
            'cliente_id': client_id,
            'timestamp': timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            'valor': value,
            'localizacao': location,
            'dispositivo': device,
            'ip': ip,
            'tipo_transacao': random.choice(['compra', 'transferência', 'saque', 'pagamento']),
            'fraude': 1 if is_fraud else 0
        }
        
        transactions.append(transaction)
    
    # Converter para DataFrame
    df = pd.DataFrame(transactions)
    
    # Ordenar por timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')
    
    return df

def save_synthetic_data(output_file, num_clients=1000, num_transactions=50000, fraud_ratio=0.01):
    """Gera e salva dados sintéticos."""
    df = generate_synthetic_transactions(num_clients, num_transactions, fraud_ratio)
    
    # Criar diretório se não existir
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Salvar como CSV
    df.to_csv(output_file, index=False)
    
    print(f"Dados sintéticos gerados e salvos em {output_file}")
    print(f"Total de transações: {len(df)}")
    print(f"Total de fraudes: {df['fraude'].sum()} ({df['fraude'].mean()*100:.2f}%)")
    
    return df

if __name__ == "__main__":
    output_file = "../../data/raw/transacoes_bancarias.csv"
    df = save_synthetic_data(output_file, num_clients=1000, num_transactions=50000, fraud_ratio=0.01)