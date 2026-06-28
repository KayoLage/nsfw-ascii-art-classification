# create_txt_data.py
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd

# Importa a função centralizada que gerencia o Cache JSON automaticamente
from gen_data_split import gen_splits_ids

TRAIN = 0.7
VAL   = 0.2
TEST  = 0.1


# ==========================================
# FUNÇÃO PARA CRIAR O SPLIT E SALVAR OS TXT
# ==========================================
def prepare_ascii_data(csv_path, output_base_dir, text_column="texto", id_column="id", test_size=0.1, val_size=0.2):
    print(f"Lendo o arquivo CSV de: {csv_path}...")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"O arquivo {csv_path} nao foi encontrado. Verifique o caminho.")
    
    if os.path.exists(output_base_dir):
        print(f"O diretório '{output_base_dir}' já existe. Nada a fazer.")
        return
    
    df = pd.read_csv(csv_path)
    
    # Tenta identificar a coluna de label automaticamente
    possible_label_cols = ["classe", "label", "class", "target"]
    label_column = next((col for col in possible_label_cols if col in df.columns), None)
    
    if label_column is None:
        label_column = [col for col in df.columns if col != text_column and col != id_column][0]
        
    print(f"Colunas detectadas -> ID: '{id_column}' | Texto: '{text_column}' | Classe: '{label_column}'")
    
    # Limpeza estrutural estrita idêntica antes de cruzar os IDs
    df = df.dropna(subset=[text_column, label_column, id_column])
    df[id_column] = df[id_column].astype(int)
    df[label_column] = df[label_column].astype(int)
    df = df[df[label_column].between(0, 5)].copy()
    df[label_column] = df[label_column].apply(lambda x: 1 if x > 1 else x)

    # --------------------------------------------------------------------------
    # CRUZA COM A FUNÇÃO CENTRALIZADA DE IDS (USA O CACHE SE EXISTIR)
    # --------------------------------------------------------------------------
    train_ids, val_ids, test_ids = gen_splits_ids(
        data_path=csv_path,
        train_size=TRAIN,
        val_size=val_size,
        test_size=test_size
    )

    # Criação do dicionário mapeador O(1) com base no JSON/Split central
    id_to_split = {i: "train" for i in train_ids}
    id_to_split.update({i: "val" for i in val_ids})
    id_to_split.update({i: "test" for i in test_ids})

    # Filtra mantendo apenas as amostras cujos IDs passaram na checagem do split
    df = df[df[id_column].isin(id_to_split.keys())].copy()
    print(f"Total de instâncias pós-sincronização por ID: {len(df)}")

    print("\nSalvando arquivos .txt no formato de pastas estruturadas...")
    for idx, row in df.iterrows():
        text_data = str(row[text_column])
        label_data = str(int(row[label_column]))
        id_real = int(row[id_column])
        
        # Recupera o split correto associado a este ID específico
        split_atual = id_to_split[id_real]
        
        target_dir = os.path.join(output_base_dir, split_atual, label_data)
        os.makedirs(target_dir, exist_ok=True)
        
        file_name = f"ascii_{id_real:04d}.txt"
        file_path = os.path.join(target_dir, file_name)
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(text_data)
            
    print(f"\n🚀 Arquivos de texto extraídos e 100% sincronizados!")


# ==========================================
# BLOCO DE EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    CSV_INPUT = ".././data/dataset_kappa_1vote.csv"
    OUTPUT_DIRECTORY = "../dataset_txt"

    prepare_ascii_data(
        csv_path=CSV_INPUT,
        output_base_dir=OUTPUT_DIRECTORY,
        text_column="texto", 
        id_column="id",       
        test_size=TEST,        
        val_size=VAL
    )