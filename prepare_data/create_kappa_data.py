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

# Merge global para processamento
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

# Contagem de votos para a regra de descarte padrão
votos_0 = (df_merged[colunas_anotadores] == 0).sum(axis=1)
votos_1 = (df_merged[colunas_anotadores] == 1).sum(axis=1)
votos_nao_sei = (df_merged[colunas_anotadores] == -1).sum(axis=1)

matriz_kappa_global = np.column_stack((votos_0, votos_1, votos_nao_sei))
kappa_global = fleiss_kappa(matriz_kappa_global, method='fleiss')

# Votação majoritária padrão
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

# 1. Salvar o arquivo dataset_kappa_final.csv normalmente
mascara_salvas = df_merged['status'] != 'dropado'
df_kappa_final_temp = df_merged[mascara_salvas][['id', 'texto', 'classe_voto']].rename(columns={'classe_voto': 'classe'})
df_kappa_final_temp['classe'] = df_kappa_final_temp['classe'].astype(int)
df_kappa_final_temp.to_csv('../data/dataset_kappa_final.csv', index=False)

# 2. Gerar e salvar o dataset_kappa_1vote.csv dropando quem tem ao menos 1 voto "Não Sei"
mascara_zero_nao_sei = (votos_nao_sei == 0) & (df_merged['status'] != 'dropado')
df_1vote_temp = df_merged[mascara_zero_nao_sei][['id', 'texto', 'classe_voto']].rename(columns={'classe_voto': 'classe'})
df_1vote_temp['classe'] = df_1vote_temp['classe'].astype(int)
os.makedirs('../data', exist_ok=True)
df_1vote_temp.to_csv('../data/dataset_kappa_1vote.csv', index=False)

print("\n[INFO] Arquivos salvos no disco com sucesso. Iniciando o teste de leitura forçada...")

# ==============================================================================
# 🌟 O TESTE SOLICITADO: LER DIRETAMENTE DO DISCO PARA CALCULAR O KAPPA
# ==============================================================================

# Carrega os arquivos finais gravados no disco
df_disco_final = pd.read_csv('../data/dataset_kappa_final.csv')
df_disco_1vote = pd.read_csv('../data/dataset_kappa_1vote.csv')

# Para recalcular o Kappa do que veio do disco, recuperamos os votos originais via inner merge
df_validacao_final = df_disco_final[['id']].merge(df_merged, on='id', how='inner')
df_validacao_1vote = df_disco_1vote[['id']].merge(df_merged, on='id', how='inner')

# Matriz para o Dataset Final Padrão (3 categorias)
v_0_f = (df_validacao_final[colunas_anotadores] == 0).sum(axis=1)
v_1_f = (df_validacao_final[colunas_anotadores] == 1).sum(axis=1)
v_ns_f = (df_validacao_final[colunas_anotadores] == -1).sum(axis=1)
matriz_final_disco = np.column_stack((v_0_f, v_1_f, v_ns_f))
kappa_filtrado = fleiss_kappa(matriz_final_disco, method='fleiss')

# Matriz para o Dataset Strict 1-Vote (Como não tem 'Não Sei', usamos 2 colunas estáveis)
v_0_1v = (df_validacao_1vote[colunas_anotadores] == 0).sum(axis=1)
v_1_1v = (df_validacao_1vote[colunas_anotadores] == 1).sum(axis=1)
matriz_1vote_disco = np.column_stack((v_0_1v, v_1_1v))
kappa_1vote = fleiss_kappa(matriz_1vote_disco, method='fleiss')

# ==============================================================================

# Métricas extras para o relatório
instancias_salvas = df_merged[mascara_salvas]
unanimes = (
    (instancias_salvas['classe_risia'] == instancias_salvas['classe_thuts']) & 
    (instancias_salvas['classe_thuts'] == instancias_salvas['classe_final_orig']) &
    (instancias_salvas['classe_risia'] != -1)
)
total_discordaram = len(instancias_salvas) - unanimes.sum()
ids_modificados = df_merged[df_merged['status'] == 'modificado']['id'].tolist()
instancias_dropadas = df_merged[df_merged['status'] == 'dropado']['id'].tolist()

# Relatório no terminal
print(f"\n=========================================")
print(f"📊 RESULTADO DOS COEFICIENTES KAPPA (TESTE VIA DISCO):")
print(f" -> Kappa Fleiss Global (Todos os IDs): {kappa_global:.4f}")
print(f" -> Kappa Fleiss Filtrado (Lido do dataset_kappa_final.csv): {kappa_filtrado:.4f}")
print(f" -> Kappa Fleiss Sem 'Não Sei' (Lido do dataset_kappa_1vote.csv): {kappa_1vote:.4f} 🚀")
print(f"=========================================\n")

# Salvar estatísticas estruturadas em JSON
distribuicao_final = df_disco_final['classe'].value_counts().to_dict()
distribuicao_1vote = df_disco_1vote['classe'].value_counts().to_dict()

estatisticas = {
    "fleiss_kappa": {
        "kappa_global": round(float(kappa_global), 4),
        "kappa_filtrado_final_via_disco": round(float(kappa_filtrado), 4),
        "kappa_strict_1vote_via_disco": round(float(kappa_1vote), 4),
        "instancias_totais_merge": int(len(df_merged)),
        "instancias_filtradas_final": int(len(df_disco_final)),
        "instancias_strict_1vote": int(len(df_disco_1vote))
    },
    "dataset_strict_1vote": {
        "total_instancias": int(len(df_disco_1vote)),
        "distribuicao_classes": {
            "classe_0": int(distribuicao_1vote.get(0, 0)),
            "classe_1": int(distribuicao_1vote.get(1, 0))
        }
    },
    "dataset_final_padrao": {
        "total_instancias": int(len(df_disco_final)),
        "distribuicao_classes": {
            "classe_0": int(distribuicao_final.get(0, 0)),
            "classe_1": int(distribuicao_final.get(1, 0))
        }
    }
}

caminho_json = 'estatisticas_kappa.json'
with open(caminho_json, 'w', encoding='utf-8') as f:
    json.dump(estatisticas, f, indent=4, ensure_ascii=False)

print(f"[OK] Teste concluído! Estatísticas salvas em: {caminho_json}")