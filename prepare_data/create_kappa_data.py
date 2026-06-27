import pandas as pd
import numpy as np
import json
import os
from statsmodels.stats.inter_rater import fleiss_kappa

print("Carregando os datasets...")

def carregar_csv_forcado(caminho, sufixo_classe, manter_texto=False):
    with open(caminho, 'r', encoding='utf-8-sig', errors='ignore') as f:
        primeira_linha = f.readline()
        separador = ';' if ';' in primeira_linha else ','

    df = pd.read_csv(caminho, sep=separador, skiprows=1, header=None)

    if df.shape[1] != 3:
        raise ValueError(f"O arquivo {caminho} possui {df.shape[1]} colunas, esperava-se 3.")

    df.columns = ['id', 'texto', sufixo_classe]

    df['id'] = pd.to_numeric(df['id'], errors='coerce')
    linhas_invalidas = df['id'].isna().sum()
    if linhas_invalidas > 0:
        print(f"[AVISO] {caminho}: {linhas_invalidas} linha(s) com 'id' não numérico foram descartadas.")
        df = df[df['id'].notna()]
    df['id'] = df['id'].astype('int64')

    if manter_texto:
        return df[['id', 'texto', sufixo_classe]]
    else:
        return df[['id', sufixo_classe]]


df_risia = carregar_csv_forcado('dataset_RISIA_completo.csv', 'classe_risia', manter_texto=True)
df_thuts = carregar_csv_forcado('dataset_THUTS.csv', 'classe_thuts', manter_texto=False)
df_final = carregar_csv_forcado('../data/dataset_final.csv', 'classe_final_orig', manter_texto=False)

print("Datasets carregados com sucesso posicional!")
print(df_risia['id'].dtype, df_thuts['id'].dtype, df_final['id'].dtype)

df_merged = df_risia.merge(df_thuts, on='id', how='inner').merge(df_final, on='id', how='inner')

colunas_anotadores = ['classe_risia', 'classe_thuts', 'classe_final_orig']

def normalizar_classe(val):
    if pd.isna(val):
        return -1
    try:
        val_int = int(float(val))
        if val_int in [0, 1]:
            return val_int
    except ValueError:
        pass
    return -1

for col in colunas_anotadores:
    df_merged[col] = df_merged[col].apply(normalizar_classe)

# 4. Matriz de votos para o Kappa de Fleiss
votos_0 = (df_merged[colunas_anotadores] == 0).sum(axis=1)
votos_1 = (df_merged[colunas_anotadores] == 1).sum(axis=1)
votos_nao_sei = (df_merged[colunas_anotadores] == -1).sum(axis=1)

matriz_kappa = np.column_stack((votos_0, votos_1))

linhas_validas_kappa = (votos_nao_sei == 0)
n_excluidas_kappa = (~linhas_validas_kappa).sum()
if n_excluidas_kappa > 0:
    print(f"[INFO] {n_excluidas_kappa} instância(s) excluída(s) do cálculo do Kappa "
          f"por conter ao menos um voto 'Não sei' (Fleiss exige avaliação completa).")

kappa_score = fleiss_kappa(matriz_kappa[linhas_validas_kappa], method='fleiss')

print(f"\n=========================================")
print(f"Coeficiente Kappa de Fleiss Calculado: {kappa_score:.4f}")
print(f"=========================================\n")

# 5. Votação e descarte
classes_finais = []
status_instancia = []

for idx, row in df_merged.iterrows():
    if votos_nao_sei.iloc[idx] >= 2:
        classes_finais.append(None)
        status_instancia.append('dropado')
    else:
        if votos_1.iloc[idx] > votos_0.iloc[idx]:
            classes_finais.append(1)
            status_instancia.append('modificado' if row['classe_final_orig'] != 1 else 'mantido')
        elif votos_0.iloc[idx] > votos_1.iloc[idx]:
            classes_finais.append(0)
            status_instancia.append('modificado' if row['classe_final_orig'] != 0 else 'mantido')
        else:
            classes_finais.append(None)
            status_instancia.append('dropado')

df_merged['classe_voto'] = classes_finais
df_merged['status'] = status_instancia

instancias_salvas = df_merged[df_merged['status'] != 'dropado']
unanimes = (instancias_salvas['classe_risia'] == instancias_salvas['classe_thuts']) & (instancias_salvas['classe_thuts'] == instancias_salvas['classe_final_orig'])
total_discordaram = len(instancias_salvas) - unanimes.sum()

ids_modificados = df_merged[df_merged['status'] == 'modificado']['id'].tolist()
instancias_dropadas = df_merged[df_merged['status'] == 'dropado']['id'].tolist()

# 6. Dataset final do Kappa
df_kappa_final = df_merged[df_merged['status'] != 'dropado'][['id', 'texto', 'classe_voto']].rename(columns={'classe_voto': 'classe'})
df_kappa_final['classe'] = df_kappa_final['classe'].astype(int)  # evita salvar 1.0/0.0 em vez de 1/0
df_kappa_final.to_csv('../data/dataset_kappa_final.csv', index=False)

# 7. Relatório no terminal
print("--- RELATÓRIO DE PROCESSAMENTO ---")
print(f"• Quantidade de instâncias que geraram discordância (não unânimes entre as salvas): {total_discordaram}")
print(f"• Quantidade de instâncias dropadas (por excesso de 'Não Sei' ou empate): {len(instancias_dropadas)}")
print(f"• Quantidade de linhas finais salvas no dataset: {len(df_kappa_final)}")
print(f"• Quantidade de IDs que tiveram a classe modificada em relação ao dataset_final original: {len(ids_modificados)}")
if len(ids_modificados) > 0:
    print(f"• Lista de IDs modificados: {ids_modificados}")

# 8. Salvar Kappa e estatísticas do dataset final em JSON
distribuicao_final = df_kappa_final['classe'].value_counts().to_dict()
total_final = len(df_kappa_final)
n_classe_0 = int(distribuicao_final.get(0, 0))
n_classe_1 = int(distribuicao_final.get(1, 0))

estatisticas = {
    "fleiss_kappa": {
        "valor": round(float(kappa_score), 4),
        "instancias_usadas_no_calculo": int(linhas_validas_kappa.sum()),
        "instancias_excluidas_por_nao_sei": int(n_excluidas_kappa)
    },
    "processamento": {
        "total_instancias_apos_merge": int(len(df_merged)),
        "instancias_discordantes": int(total_discordaram),
        "instancias_dropadas": int(len(instancias_dropadas)),
        "ids_dropados": [int(i) for i in instancias_dropadas],
        "instancias_modificadas": int(len(ids_modificados)),
        "ids_modificados": [int(i) for i in ids_modificados]
    },
    "dataset_final": {
        "total_instancias": int(total_final),
        "distribuicao_classes": {
            "classe_0": n_classe_0,
            "classe_1": n_classe_1
        },
        "proporcao_classes": {
            "classe_0": round(n_classe_0 / total_final, 4) if total_final > 0 else 0.0,
            "classe_1": round(n_classe_1 / total_final, 4) if total_final > 0 else 0.0
        }
    }
}

caminho_json = 'estatisticas_kappa.json'
with open(caminho_json, 'w', encoding='utf-8') as f:
    json.dump(estatisticas, f, indent=4, ensure_ascii=False)

print(f"\n[OK] Estatísticas salvas em: {caminho_json}")