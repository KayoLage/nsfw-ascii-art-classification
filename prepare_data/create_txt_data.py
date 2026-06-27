# create_txt_data.py
import os
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================
# FUNÇÃO DE REPRODUTIBILIDADE
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


# ==========================================
# FUNÇÃO PARA CRIAR O SPLIT E SALVAR OS TXT
# ==========================================
def prepare_ascii_data(csv_path, output_base_dir, text_column="texto", id_column="id", test_size=0.1, val_size=0.1, seed=42):
    print(f"Lendo o arquivo CSV de: {csv_path}...")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"O arquivo {csv_path} nao foi encontrado. Verifique o caminho.")
        
    df = pd.read_csv(csv_path)
    
    # Tenta identificar a coluna de label automaticamente se nao for informada
    possible_label_cols = ["label", "classe", "class", "target"]
    label_column = None
    for col in possible_label_cols:
        if col in df.columns:
            label_column = col
            break
            
    if label_column is None:
        label_column = [col for col in df.columns if col != text_column and col != id_column][0]
        
    print(f"Colunas detectadas -> ID: '{id_column}' | Texto: '{text_column}' | Classe: '{label_column}'")
    print(f"Total de instâncias encontradas no CSV: {len(df)}")

    # Remove possíveis linhas nulas por segurança
    df = df.dropna(subset=[text_column, label_column, id_column])
    
    # 1. Separa o bloco de Treino (80%) do bloco de Validação + Teste (20%)
    train_df, temp_df = train_test_split(
        df, 
        test_size=(test_size + val_size), 
        random_state=seed, 
        stratify=df[label_column]  # Garante a mesma proporção de classes 0 e 1 em todos os splits
    )
    
    # 2. Divide os 20% restantes entre Validação e Teste conforme proporções informadas
    # Calcula a proporção do test_size em relação ao bloco temporário de 20%
    relative_test_ratio = test_size / (test_size + val_size)
    val_df, test_df = train_test_split(
        temp_df, 
        test_size=relative_test_ratio, 
        random_state=seed, 
        stratify=temp_df[label_column]
    )
    
    splits = {
        "train": train_df,
        "val": val_df,
        "test": test_df
    }
    
    print("\nDistribuicao dos splits:")
    for split_name, split_df in splits.items():
        print(f" - {split_name.upper()}: {len(split_df)} amostras")

    print("\nSalvando arquivos .txt no formato de pastas...")
    
    # Varre os dataframes e cria os arquivos físicos no disco mantendo a rastreabilidade por ID
    for split_name, split_df in splits.items():
        for idx, row in split_df.iterrows():
            text_data = str(row[text_column])
            label_data = str(int(row[label_column])) # Garante que vire string '0' ou '1'
            
            # Estrutura de pastas compatível: dataset_txt/{train|val|test}/{0|1}/
            target_dir = os.path.join(output_base_dir, split_name, label_data)
            os.makedirs(target_dir, exist_ok=True)
            
            # ALTERAÇÃO: Extrai o ID real do CSV e formata com preenchimento de zeros à esquerda (ex: ascii_0010.txt)
            id_real = int(row[id_column])
            file_name = f"ascii_{id_real:04d}.txt"
            file_path = os.path.join(target_dir, file_name)
            
            # Grava a string pura preservando caracteres especiais e quebras de linha do ASCII Art
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(text_data)
                
    print(f"\nSucesso! Os dados foram extraídos e organizados em '{output_base_dir}/'")


# ==========================================
# BLOCO DE EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    # Garante a consistência determinística global antes de fatiar o dataset
    set_seed(42)

    CSV_INPUT = ".././data/dataset_kappa_final.csv"
    OUTPUT_DIRECTORY = "../dataset_txt"

    # Define as proporções exatas (70% treino, 20% validação, 10% teste)
    prepare_ascii_data(
        csv_path=CSV_INPUT,
        output_base_dir=OUTPUT_DIRECTORY,
        text_column="texto", 
        id_column="id",       # Passando explicitamente a coluna identificadora
        test_size=0.1,        # 10% para teste
        val_size=0.2,        # 20% para validação
        seed=42              
    )