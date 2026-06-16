import os
from collections import defaultdict

def analisar_proporcoes_dataset(dataset_raiz):
    print("=" * 65)
    print(f"📊 ANALISANDO O DATASET EM: {dataset_raiz}")
    print("=" * 65)
    
    # Splits esperados no formato YOLO Classification
    splits = ['train', 'val', 'test']
    
    # Estrutura para armazenar os dados: {split: {classe: contagem}}
    dados_dataset = {}
    todas_classes = set()
    
    # 1. Varredura dos arquivos
    for split in splits:
        split_path = os.path.join(dataset_raiz, split)
        if not os.path.exists(split_path):
            print(f"⚠️  Aviso: Pasta do split '{split}' não foi encontrada em {split_path}")
            continue
            
        dados_dataset[split] = defaultdict(int)
        
        # Lista as subpastas (classes) dentro do split
        classes = [c for c in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, c))]
        
        for classe in classes:
            todas_classes.add(classe)
            classe_path = os.path.join(split_path, classe)
            
            # Conta apenas arquivos válidos (ignora arquivos ocultos como .DS_Store)
            arquivos = [f for f in os.listdir(classe_path) if os.path.isfile(os.path.join(classe_path, f)) and not f.startswith('.')]
            dados_dataset[split][classe] = len(arquivos)

    # Ordena as classes para exibição padronizada
    classes_ordenadas = sorted(list(todas_classes))
    
    # 2. Exibição dos resultados por Split
    totais_por_classe_global = defaultdict(int)
    total_geral_imagens = 0
    
    for split, contagem_classes in dados_dataset.items():
        total_split = sum(contagem_classes.values())
        total_geral_imagens += total_split
        
        print(f"\n📂 Split: {split.upper()} (Total de imagens: {total_split})")
        print("-" * 50)
        
        if total_split == 0:
            print("  (Split vazio ou sem imagens)")
            continue
            
        for classe in classes_ordenadas:
            qtd = contagem_classes[classe]
            proporcao = (qtd / total_split) * 100
            totais_por_classe_global[classe] += qtd
            
            print(f"  └── Classe [{classe}]: {qtd} imagens ({proporcao:.2f}%)")
            
    # 3. Resumo Geral Combinado (Dataset Inteiro)
    print("\n" + "=" * 65)
    print(f"🌎 RESUMO GLOBAL DO DATASET (Total Geral: {total_geral_imagens} imagens)")
    print("=" * 65)
    
    for classe in classes_ordenadas:
        qtd_total = totais_por_classe_global[classe]
        prop_global = (qtd_total / total_geral_imagens) * 100 if total_geral_imagens > 0 else 0
        
        # Calcula a razão de desbalanço baseada na classe minoritária
        print(f" 📦 Classe [{classe}]: {qtd_total} imagens no total ({prop_global:.2f}%)")
        
    print("=" * 65)

if __name__ == "__main__":
    # Ajuste o caminho para bater com a raiz do seu dataset
    DATASET_RAIZ = "./dataset_yolo_res1024" 
    
    analisar_proporcoes_dataset(DATASET_RAIZ)