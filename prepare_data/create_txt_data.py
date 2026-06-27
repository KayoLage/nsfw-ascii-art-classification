# create_txt_data.py
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from sklearn.model_selection import train_test_split

from set_global_seed import set_global_seed, SEED_GLOBAL

# ==========================================
# FUNÇÃO PARA CRIAR O SPLIT E SALVAR OS TXT
# ==========================================
def prepare_ascii_data(csv_path, output_base_dir, text_column="texto", id_column="id", test_size=0.1, val_size=0.2, seed=SEED_GLOBAL):
    print(f"Lendo o arquivo CSV de: {csv_path}...")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"O arquivo {csv_path} nao foi encontrado. Verifique o caminho.")
        
    df = pd.read_csv(csv_path)
    
    # Tenta identificar a coluna de label automaticamente se nao for informada
    possible_label_cols = ["classe", "label", "class", "target"]
    label_column = None
    for col in possible_label_cols:
        if col in df.columns:
            label_column = col
            break
            
    if label_column is None:
        label_column = [col for col in df.columns if col != text_column and col != id_column][0]
        
    print(f"Colunas detectadas -> ID: '{id_column}' | Texto: '{text_column}' | Classe: '{label_column}'")
    
    # Alinhamento em cascata obrigatório antes do split
    df = df[df[label_column].between(0, 5)].copy()
    df[label_column] = df[label_column].astype(int).apply(lambda x: 1 if x > 1 else x)
    df = df.dropna(subset=[text_column, label_column, id_column])
    
    print(f"Total de instâncias pós-filtragem unificada: {len(df)}")

    # 1. Separa o bloco de Treino (70%) do bloco de Validação + Teste (30%)
    train_df, temp_df = train_test_split(
        df, 
        test_size=(test_size + val_size), 
        random_state=seed, 
        stratify=df[label_column]
    )
    
    # 2. Divide os 30% restantes entre Validação (20%) e Teste (10%)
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
    
    for split_name, split_df in splits.items():
        for idx, row in split_df.iterrows():
            text_data = str(row[text_column])
            label_data = str(int(row[label_column]))
            
            target_dir = os.path.join(output_base_dir, split_name, label_data)
            os.makedirs(target_dir, exist_ok=True)
            
            id_real = int(row[id_column])
            file_name = f"ascii_{id_real:04d}.txt"
            file_path = os.path.join(target_dir, file_name)
            
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(text_data)
                
    print(f"\nSucesso! Os dados foram extraídos e organizados em '{output_base_dir}/'")


# ==========================================
# BLOCO DE EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    set_global_seed(absolute_determinism=False)

    CSV_INPUT = ".././data/dataset_kappa_final.csv"
    OUTPUT_DIRECTORY = "../dataset_txt"

    prepare_ascii_data(
        csv_path=CSV_INPUT,
        output_base_dir=OUTPUT_DIRECTORY,
        text_column="texto", 
        id_column="id",       
        test_size=0.1,        
        val_size=0.2,         
        seed=SEED_GLOBAL            
    )