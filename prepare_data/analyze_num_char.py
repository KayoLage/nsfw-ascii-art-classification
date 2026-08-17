import numpy as np
import pandas as pd

# ==============================================================================
# CONFIGURAÇÕES
# ==============================================================================
# Substitua pelo caminho correto do seu arquivo se necessário
DATA_PATH = "../data/dataset_final.csv"
COLUNA_TEXTO = "texto"

# ==============================================================================
# PROCESSAMENTO
# ==============================================================================
print("Carregando o dataset...")
df = pd.read_csv(DATA_PATH)

# Garante que tudo seja tratado como string e remove possíveis valores nulos
df[COLUNA_TEXTO] = df[COLUNA_TEXTO].astype(str)

print("Analisando volume de caracteres...")

# 1. Total absoluto de caracteres na arte ASCII inteira
df["total_caracteres"] = df[COLUNA_TEXTO].apply(len)

# 2. Comprimento da maior linha de cada arte (útil para o tamanho da matriz)
df["maior_linha_caracteres"] = df[COLUNA_TEXTO].apply(
    lambda t: max(len(linha) for linha in t.splitlines()) if t.strip() else 0
)

# Definindo os percentis que queremos analisar (de 10% a 100%)
percentis_alvo = [10, 25, 50, 75, 90, 95, 99, 100]

# ==============================================================================
# EXIBIÇÃO DOS RESULTADOS
# ==============================================================================
print("\n" + "=" * 60)
print("📊 ESTATÍSTICAS E PERCENTIS DO DATASET DE ASCII ART")
print("=" * 60)

print(f"Total de registros analisados: {len(df)}")
print(f"Média de caracteres por arte:  {df['total_caracteres'].mean():.2f}")
print(f"Média da maior linha da arte:  {df['maior_linha_caracteres'].mean():.2f}")
print("-" * 60)

print(f"{'Percentil':<12} | {'Total de Caracteres':<22} | {'Largura Máxima (Linha)':<22}")
print("-" * 60)

for p in percentis_alvo:
    val_total = np.percentile(df["total_caracteres"], p)
    val_linha = np.percentile(df["maior_linha_caracteres"], p)
    # Exibe o percentil 50% destacando que é a Mediana
    p_label = f"P{p} (Mediana)" if p == 50 else f"P{p}"
    print(f"{p_label:<12} | {int(val_total):<22} | {int(val_linha):<22}")

print("=" * 60)