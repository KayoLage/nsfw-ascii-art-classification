# vot_and_create_kappa_val.py
import os
import pandas as pd
import numpy as np

def limpar_e_validar_classe(val):
    s = str(val).strip().split('.')[0]
    if s in ['0', '1']:
        return int(s)
    return -1  # Flag para 'NAO_SABE'

def mapear_para_exibicao(val):
    if val == 0: return '0'
    if val == 1: return '1'
    return 'NAO_SABE'

def calcular_fleiss_kappa(matrix):
    N, n = matrix.shape
    num_classes = 2
    contagens = np.zeros((N, num_classes))
    for c in range(num_classes):
        contagens[:, c] = np.sum(matrix == c, axis=1)
        
    p = np.sum(contagens, axis=0) / (N * n)
    P_i = (np.sum(contagens**2, axis=1) - n) / (n * (n - 1))
    P_mean = np.mean(P_i)
    P_e = np.sum(p**2)
    
    if 1 - P_e == 0:
        return 1.0
    return (P_mean - P_e) / (1 - P_e)

def executar_levantamento_triplo(path_final, path_tabajaras, path_matheus, output_csv='desacordos_e_incertezas.csv'):
    print("============================================================")
    print("🤖 CALCULADORA MULTI-ANOTADOR + CONSOLIDADOR DE VOTOS")
    print("============================================================")
    
    df_final = pd.read_csv(path_final)
    df_tab = pd.read_csv(path_tabajaras)
    df_mat = pd.read_csv(path_matheus)
    
    df_final['id'] = df_final['id'].astype(str).str.strip()
    df_tab['id'] = df_tab['id'].astype(str).str.strip()
    df_mat['id'] = df_mat['id'].astype(str).str.strip()
    
    df_tab['classe_limpa'] = df_tab['classe'].apply(limpar_e_validar_classe)
    df_mat['classe_limpa'] = df_mat['classe'].apply(limpar_e_validar_classe)
    
    dict_tab = dict(zip(df_tab['id'], df_tab['classe_limpa']))
    dict_mat = dict(zip(df_mat['id'], df_mat['classe_limpa']))
    
    total_ids = len(df_final)
    
    votos_mestre, votos_tabajaras, votos_matheus, textos_arte = [], [], [], []
    indices_para_manter = []
    classes_voto_final = []
    cont_modificadas = 0  # 🌟 Rastreador de classes alteradas do mestre
    
    for idx_original, row in df_final.iterrows():
        idx = row['id']
        c_mestre = limpar_e_validar_classe(row['classe'])
        c_tab = dict_tab.get(idx, c_mestre)
        c_mat = dict_mat.get(idx, c_mestre)
        
        texto_original = row.get('texto', '') 
        
        votos_mestre.append(c_mestre)
        votos_tabajaras.append(c_tab)
        votos_matheus.append(c_mat)
        textos_arte.append(texto_original)
        
        # Regra de Exclusão: Se ambos os revisores votaram "Não Sabe", descarta a instância
        if c_tab == -1 and c_mat == -1:
            continue
            
        # Apura os votos válidos (0 ou 1) entre os 3 anotadores
        votos_validos = [v for v in [c_mestre, c_tab, c_mat] if v in [0, 1]]
        if len(votos_validos) == 0:
            continue
            
        c0 = votos_validos.count(0)
        c1 = votos_validos.count(1)
        
        # Determinação da classe majoritária
        if c0 > c1:
            classe_vencedora = 0
        elif c1 > c0:
            classe_vencedora = 1
        else:
            classe_vencedora = c_mestre
            
        # 🌟 Verifica se a votação alterou o rótulo original do mestre
        if classe_vencedora != c_mestre:
            cont_modificadas += 1
            
        indices_para_manter.append(idx_original)
        classes_voto_final.append(classe_vencedora)
        
    df_triplo = pd.DataFrame({
        'id': df_final['id'],
        'classe_mestre': votos_mestre,
        'classe_tabajara': votos_tabajaras,
        'classe_matheus': votos_matheus,
        'texto': textos_arte
    })
    
    # Engenharia de filtragem para a planilha de desacertos (CSV de auditoria)
    condicao_desacordo = (
        (df_triplo['classe_mestre'] != df_triplo['classe_tabajara']) | 
        (df_triplo['classe_mestre'] != df_triplo['classe_matheus']) | 
        (df_triplo['classe_tabajara'] != df_triplo['classe_matheus'])
    )
    condicao_ambos_nao_sabem = (df_triplo['classe_tabajara'] == -1) & (df_triplo['classe_matheus'] == -1)
    
    df_auditoria = df_triplo[condicao_desacordo | condicao_ambos_nao_sabem].copy()
    
    motivos = []
    for _, r in df_auditoria.iterrows():
        if r['classe_tabajara'] == -1 and r['classe_matheus'] == -1:
            motivos.append("Ambos Nao Sabem")
        else:
            motivos.append("Desacordo de Classes")
    df_auditoria['motivo_auditoria'] = motivos
    
    df_auditoria['classe_mestre'] = df_auditoria['classe_mestre'].apply(mapear_para_exibicao)
    df_auditoria['classe_tabajara'] = df_auditoria['classe_tabajara'].apply(mapear_para_exibicao)
    df_auditoria['classe_matheus'] = df_auditoria['classe_matheus'].apply(mapear_para_exibicao)
    
    colunas_ordenadas = ['id', 'motivo_auditoria', 'classe_mestre', 'classe_tabajara', 'classe_matheus', 'texto']
    df_auditoria = df_auditoria[colunas_ordenadas]
    df_auditoria.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"💾 Planilha de auditoria salva em: {output_csv}")
    print(f"   ➔ Total de instâncias para revisão manual: {len(df_auditoria)}")
    print("-" * 60)
    
    # GERAÇÃO E ANÁLISE DO DATASET FINAL CONSOLIDADO
    path_final_kappa = '../data/dataset_final_kappa.csv'
    df_final_kappa = df_final.iloc[indices_para_manter].copy()
    df_final_kappa['classe'] = classes_voto_final
    
    # Reordena a coluna 'id' sequencialmente devido aos descartes
    df_final_kappa['id'] = range(len(df_final_kappa))
    df_final_kappa.to_csv(path_final_kappa, index=False, encoding='utf-8')
    
    # 🌟 RELATÓRIO DE ALTERAÇÕES SOLICITADO PELO USUÁRIO
    total_removidos = total_ids - len(df_final_kappa)
    print(f"♻️  MUDANÇA DE ESCOPO DO DATASET (REMOÇÕES):")
    if total_removidos > 0:
        print(f"   ➔ Houve remoção de instâncias!")
        print(f"   ➔ De: {total_ids} para: {len(df_final_kappa)} (Total removido: {total_removidos})")
    else:
        print(f"   ➔ Nenhuma instância foi removida do conjunto original ({total_ids}).")
    print("-" * 60)
    
    print(f"🔄 ALTERAÇÃO DE RÓTULOS (CONSENSO DA VOTAÇÃO):")
    print(f"   ➔ Instâncias modificadas em relação à classe do mestre: {cont_modificadas}")
    print(f"💾 Dataset definitivo salvo em: {path_final_kappa}")
    print("-" * 60)
    
    # Execução do cálculo estatístico do Kappa (apenas com dados puros)
    condicao_validos = (
        (df_triplo['classe_mestre'] != -1) & 
        (df_triplo['classe_tabajara'] != -1) & 
        (df_triplo['classe_matheus'] != -1)
    )
    df_validos = df_triplo[condicao_validos].copy()
    matrix_ratings = df_validos[['classe_mestre', 'classe_tabajara', 'classe_matheus']].to_numpy()
    kappa_fleiss = calcular_fleiss_kappa(matrix_ratings)
    
    if kappa_fleiss <= 0.80: interpretacao = "Concordância moderada/substancial"
    else: interpretacao = "Concordância quase perfeita (Excelente)"
        
    print(f"📈 METRICAS DE CONFIANÇA DO DATASET:")
    print(f"   ➔ Coeficiente Kappa de Fleiss (3 Raters): {kappa_fleiss:.4f}")
    print(f"   ➔ Status:                                 {interpretacao}")
    print("============================================================")

if __name__ == "__main__":
    PATH_FINAL     = '../data/dataset_final.csv'
    PATH_TABAJARAS = 'dataset_TABAJARAS.csv'
    PATH_MATHEUS   = 'dataset_MATHEUS.csv'
    
    try:
        executar_levantamento_triplo(PATH_FINAL, PATH_TABAJARAS, PATH_MATHEUS)
    except Exception as e:
        print(f"\n💥 Erro crítico de pipeline: {e}")