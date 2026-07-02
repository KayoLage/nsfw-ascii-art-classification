# gen_data_split.py

import os
import sys
import math
import json
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from set_global_seed import SEED_GLOBAL

# Frações split
TRAIN_SIZE = 0.7
VAL_SIZE = 0.2
TEST_SIZE = 0.1

if not math.isclose(TRAIN_SIZE + VAL_SIZE + TEST_SIZE, 1.0):
    raise ValueError("As frações de treino, validação e teste devem somar exatamente 1.0!")

# Define o caminho do JSON no mesmo diretório em que este script reside
CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"split{SEED_GLOBAL}_cache.json")

def gen_splits_ids(data_path):
    """
    Retorna três listas de IDs (treino, validação e teste).
    Se o arquivo 'splits_cache.json' existir, lê diretamente dele.
    Caso contrário, regera os splits do zero e salva o JSON.
    """
    # 1. TENTA LER DO CACHE JSON
    if os.path.exists(CACHE_PATH):
        print(f"📦 [CACHE HITS] Carregando partições diretamente de: {CACHE_PATH}")
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            cache_data = json.load(f)
        return cache_data["train"], cache_data["val"], cache_data["test"]

    # 2. REGERA DO ZERO SE O JSON NÃO EXISTIR
    print("⚡ [CACHE MISS] JSON de splits não encontrado ou deletado. Regerando partições...")
    
    df = pd.read_csv(data_path)

    # Higienização estrita idêntica
    df = df.dropna(subset=["texto", "classe", "id"])
    df["classe"] = df["classe"].astype(int)
    df["id"] = df["id"].astype(int)
    df = df[df["classe"].between(0, 5)].copy()
    df["classe"] = df["classe"].apply(lambda x: 1 if x > 1 else x)

    # Ordenação absoluta de desempate para garantir reprodutibilidade justa ao recriar o JSON
    df = df.sort_values(by=["id", "texto"]).reset_index(drop=True)

    # Fatiamento principal (Treino vs Bloco Temporário)
    temp_size = round(VAL_SIZE + TEST_SIZE, 2)
    train_df, temp_df = train_test_split(
        df, test_size=temp_size, random_state=SEED_GLOBAL, stratify=df["classe"]
    )

    # Fatiamento secundário (Validação vs Teste)
    relative_test_size = round(TEST_SIZE / temp_size, 2)
    val_df, test_df = train_test_split(
        temp_df, 
        test_size=relative_test_size, 
        random_state=SEED_GLOBAL, 
        stratify=temp_df["classe"]
    )

    # Converte os IDs em listas nativas do Python
    train_ids = train_df["id"].tolist()
    val_ids = val_df["id"].tolist()
    test_ids = test_df["id"].tolist()

    # 3. SALVA O NOVO MAPA DE IDS NO JSON
    cache_data = {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids
    }
    
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache_data, f, indent=4)
        
    print(f"💾 [CACHE SALVO] Novo arquivo de splits gravado com sucesso em: {CACHE_PATH}")
    return train_ids, val_ids, test_ids

if __name__ == "__main__":
    # Teste rápido para verificar se a função funciona corretamente
    CSV_INPUT = ".././data/dataset_kappa_1vote.csv"
    train_ids, val_ids, test_ids = gen_splits_ids(data_path=CSV_INPUT)
    print(f"Treino: {len(train_ids)} | Validação: {len(val_ids)} | Teste: {len(test_ids)}")