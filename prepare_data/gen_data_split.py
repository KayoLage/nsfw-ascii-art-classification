# gen_data_split.py

import os
import sys
import math
import json
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from set_global_seed import SEED_GLOBAL

# Frações split
TRAIN_SIZE = 0.7
VAL_SIZE = 0.2
TEST_SIZE = 0.1

# Validação cruzada K-Fold
N_FOLDS_DEFAULT = 10
VAL_FRACTION_WITHIN_TRAINVAL = 0.2  # fatia de validação dentro do bloco de treino+val de cada fold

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


def _kfold_cache_path(n_splits):
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)), f"kfold{n_splits}_seed{SEED_GLOBAL}_cache.json"
    )


def gen_kfold_splits_ids(data_path, n_splits=N_FOLDS_DEFAULT, val_fraction=VAL_FRACTION_WITHIN_TRAINVAL):
    """
    Gera n_splits folds estratificados e DISJUNTOS (StratifiedKFold de verdade):
    cada instância cai no conjunto de TESTE em exatamente um fold ao longo das
    n_splits rodadas (cobertura completa, sem overlap) — diferente de repetir o
    split 70/20/10 com seeds diferentes, que é reamostragem aleatória repetida.

    Dentro de cada fold, o bloco de treino+validação (as outras n_splits-1 partes)
    é sub-dividido de forma estratificada em treino/validação (para early stopping).

    Retorna uma lista de n_splits dicts: [{"train": [...], "val": [...], "test": [...]}, ...]
    Cacheado em JSON para garantir que texto, imagens e avaliação usem sempre os
    mesmos IDs por fold.
    """
    cache_path = _kfold_cache_path(n_splits)

    if os.path.exists(cache_path):
        print(f"📦 [CACHE HIT] Carregando {n_splits}-fold splits de: {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            cache_data = json.load(f)
        return cache_data["folds"]

    print(f"⚡ [CACHE MISS] JSON de {n_splits}-fold não encontrado. Regerando partições do zero...")

    df = pd.read_csv(data_path)

    # Higienização estrita idêntica à do split único
    df = df.dropna(subset=["texto", "classe", "id"])
    df["classe"] = df["classe"].astype(int)
    df["id"] = df["id"].astype(int)
    df = df[df["classe"].between(0, 5)].copy()
    df["classe"] = df["classe"].apply(lambda x: 1 if x > 1 else x)

    # Ordenação absoluta de desempate para garantir reprodutibilidade justa ao recriar o JSON
    df = df.sort_values(by=["id", "texto"]).reset_index(drop=True)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED_GLOBAL)

    folds = []
    for trainval_idx, test_idx in skf.split(df, df["classe"]):
        trainval_df = df.iloc[trainval_idx]
        test_df = df.iloc[test_idx]

        train_df, val_df = train_test_split(
            trainval_df, test_size=val_fraction, random_state=SEED_GLOBAL,
            stratify=trainval_df["classe"]
        )

        folds.append({
            "train": train_df["id"].tolist(),
            "val": val_df["id"].tolist(),
            "test": test_df["id"].tolist(),
        })

    cache_data = {"n_splits": n_splits, "seed": SEED_GLOBAL, "folds": folds}
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache_data, f, indent=4)

    print(f"💾 [CACHE SALVO] Novo arquivo de {n_splits}-fold splits gravado em: {cache_path}")
    return folds


if __name__ == "__main__":
    # Teste rápido para verificar se as funções funcionam corretamente
    CSV_INPUT = ".././data/dataset_kappa_1vote.csv"

    train_ids, val_ids, test_ids = gen_splits_ids(data_path=CSV_INPUT)
    print(f"[Split único] Treino: {len(train_ids)} | Validação: {len(val_ids)} | Teste: {len(test_ids)}")

    print("\n--- Testando geração de 10-fold CV ---")
    folds = gen_kfold_splits_ids(data_path=CSV_INPUT, n_splits=10)
    for i, f in enumerate(folds):
        print(f"Fold {i}: Treino={len(f['train'])} | Val={len(f['val'])} | Teste={len(f['test'])}")