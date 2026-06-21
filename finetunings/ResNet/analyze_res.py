# -*- coding: utf-8 -*-
import os
import numpy as np
from PIL import Image
from tqdm import tqdm

def analisar_percentis_dataset(dataset_dir, txt_output_path="outliers_classe_1.txt"):
    larguras = []
    alturas = []
    
    # Variáveis para rastrear os valores máximos e os caminhos dos arquivos da Classe 1
    max_w_c1 = -1
    max_h_c1 = -1
    caminho_max_w_c1 = ""
    caminho_max_h_c1 = ""
    
    # ALTERAÇÃO: Lista para coletar ABSOLUTAMENTE TODOS os outliers > 1024 na Classe 1
    todos_grandes_c1 = []
    
    larguras_c1 = []
    alturas_c1 = []
    
    extensoes_validas = ('.png', '.jpg', '.jpeg', '.bmp')
    caminhos_imagens = []
    
    for raiz, _, arquivos in os.walk(dataset_dir):
        for arquivo in arquivos:
            if arquivo.lower().endswith(extensoes_validas):
                caminhos_imagens.append(os.path.join(raiz, arquivo))
                
    if not caminhos_imagens:
        print(f"❌ Erro: Nenhuma imagem encontrada no diretório '{dataset_dir}'.")
        return
        
    print(f"🔍 Encontradas {len(caminhos_imagens)} imagens para análise.")
    print("📊 Extraindo dimensões de largura e altura...")
    
    for caminho in tqdm(caminhos_imagens, desc="Mapeando resoluções"):
        try:
            with Image.open(caminho) as img:
                w, h = img.size
                larguras.append(w)
                alturas.append(h)
                
                # Identifica a classe olhando o nome da pasta pai imediata
                pasta_classe = os.path.basename(os.path.dirname(caminho))
                if pasta_classe == '1':
                    larguras_c1.append(w)
                    alturas_c1.append(h)
                    
                    # ALTERAÇÃO: Coleta TODAS as imagens maiores que 1024px sem limite de parada
                    if w > 1024 or h > 1024:
                        todos_grandes_c1.append({
                            'nome': os.path.basename(caminho),
                            'largura': w,
                            'altura': h,
                            'caminho_completo': caminho
                        })
                    
                    # Guarda dinamicamente o arquivo recordista absoluto
                    if w > max_w_c1:
                        max_w_c1 = w
                        caminho_max_w_c1 = caminho
                    if h > max_h_c1:
                        max_h_c1 = h
                        caminho_max_h_c1 = caminho
                    
        except Exception as e:
            print(f"\n⚠️ Erro ao processar o arquivo {caminho}: {e}")

    larguras = np.array(larguras)
    alturas = np.array(alturas)
    larguras_c1 = np.array(larguras_c1)
    alturas_c1 = np.array(alturas_c1)
    
    percentis = [50, 75, 90, 95, 98, 99, 100]
    
    print("\n" + "=" * 55)
    print("📊   ANÁLISE DE RESOLUÇÃO E OUTLIERS DO DATASET   ")
    print("=" * 55)
    print(f"Diretório analisado: {dataset_dir}")
    print(f"Total de amostras:   {len(caminhos_imagens)} imagens")
    print(f"Total na Classe 1:   {len(larguras_c1)} imagens")
    print("-" * 55)
    print(f"Mínimo Absoluto   -> Largura: {larguras.min():4d}px | Altura: {alturas.min():4d}px")
    print(f"Média Aritmética  -> Largura: {int(larguras.mean()):4d}px | Altura: {int(alturas.mean()):4d}px")
    print("-" * 55)
    
    for p in percentis:
        p_w = np.percentile(larguras, p)
        p_h = np.percentile(alturas, p)
        prefixo = "⭐ " if p == 100 else "  "
        print(f"{prefixo}Percentil {p:3d}%  -> Largura: {int(p_w):4d}px | Altura: {int(p_h):4d}px")
        
    print("-" * 55)
    if len(larguras_c1) > 0:
        pct_grandes = (len(todos_grandes_c1) / len(larguras_c1)) * 100
        print("🎯   MÁXIMOS E IDENTIFICAÇÃO DE IMAGENS DA CLASSE 1   ")
        print(f"  🔥 Largura Máxima: {max_w_c1}px")
        print(f"     └─ Arquivo: {caminho_max_w_c1}")
        print(f"  🔥 Altura Máxima:  {max_h_c1}px")
        print(f"     └─ Arquivo: {caminho_max_h_c1}")
        print("-" * 55)
        print(f"  🚀 Imagens que ultrapassam 1024px na Classe 1: {len(todos_grandes_c1)} de {len(larguras_c1)} ({pct_grandes:.2f}%)")
        
        # ALTERAÇÃO: Escrita científica estruturada de todos os 137 itens no arquivo .txt
        print(f"  📝 Escrevendo a lista completa de todos os outliers em: {txt_output_path}...")
        
        # Ordena a lista de saída por altura de forma decrescente para facilitar sua análise visual
        todos_grandes_c1 = sorted(todos_grandes_c1, key=lambda x: max(x['largura'], x['altura']), reverse=True)
        
        with open(txt_output_path, "w", encoding="utf-8") as f:
            f.write("=======================================================\n")
            f.write("📋 LISTA COMPLETA DE IMAGENS OUTLIERS (>1024px) - CLASSE 1\n")
            f.write("=======================================================\n")
            f.write(f"Diretório de Origem: {dataset_dir}\n")
            f.write(f"Total de Outliers Detectados: {len(todos_grandes_c1)} imagens de {len(larguras_c1)}\n")
            f.write("Formatado por ordem decrescente de maior dimensão espacial.\n")
            f.write("-------------------------------------------------------\n\n")
            
            for i, item in enumerate(todos_grandes_c1, 1):
                f.write(f"[{i:03d}] Arquivo: {item['nome']}\n")
                f.write(f"      Dimensões: {item['largura']}x{item['altura']}px\n")
                f.write(f"      Caminho:   {item['caminho_completo']}\n")
                f.write("-" * 55 + "\n")
                
        print(f"  ✅ Concluído! Arquivo '{txt_output_path}' gerado com sucesso.")
    else:
        print("⚠️ Nenhuma imagem identificada na subpasta '1'.")
    print("=" * 55)

if __name__ == "__main__":
    DATASET_PATH = "../../dataset_resnet"
    
    if os.path.exists(DATASET_PATH):
        analisar_percentis_dataset(DATASET_PATH)
    else:
        print(f"Erro: O caminho '{DATASET_PATH}' não existe. Verifique o diretório atual.")