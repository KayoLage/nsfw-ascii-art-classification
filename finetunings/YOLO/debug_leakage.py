import os
import random
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

# ==============================================================================
# CONFIGURAÇÕES DE PATH (MANTENDO O SEU PADRÃO)
# ==============================================================================
FONTE_PATH = "../../unifont-15.0.04.ttf"
RESOLUCAO_YOLO = 224
data_path = '../../data/dataset_clean.csv'
coluna_texto = "texto"
coluna_classe = "classe"
OUTPUT_DIR = "./inspecao_duplicatas"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# REPRODUÇÃO DO SEU PIPELINE DE IMAGEM
# ==========================================
def text_to_img_proporcional(texto, tamanho_fonte=16):
    linhas = str(texto).splitlines()
    try:
        fonte = ImageFont.truetype(FONTE_PATH, tamanho_fonte, encoding="unic")
    except IOError:
        print(f"Erro: Fonte '{FONTE_PATH}' não encontrada.")
        return None

    imagem_temp = Image.new("L", (1, 1))
    draw_temp = ImageDraw.Draw(imagem_temp)
    bbox = draw_temp.textbbox((0, 0), "⣿", font=fonte)

    largura_char = bbox[2] - bbox[0]
    ascent, descent = fonte.getmetrics()
    altura_real_linha = ascent + descent

    largura_max_chars = max(len(linha) for linha in linhas) if linhas else 0
    largura_img = largura_max_chars * largura_char
    altura_img = len(linhas) * altura_real_linha

    if largura_img == 0 or altura_img == 0:
        return Image.new("L", (RESOLUCAO_YOLO, RESOLUCAO_YOLO), color=0)

    imagem = Image.new("L", (largura_img, altura_img), color=0)
    draw = ImageDraw.Draw(imagem)

    for y, line in enumerate(linhas):
        draw.text((0, y * altura_real_linha), line, font=fonte, fill=255)

    return imagem

def apply_letterbox(img_proporcional, target_size=224):
    w_orig, h_orig = img_proporcional.size
    scale = min(target_size / w_orig, target_size / h_orig)
    w_new = int(w_orig * scale)
    h_new = int(h_orig * scale)
    
    img_resized = img_proporcional.resize((w_new, h_new), Image.Resampling.LANCZOS)
    img_rgb = img_resized.convert("RGB")
    canvas_final = Image.new("RGB", (target_size, target_size), color=(0, 0, 0))
    
    x_offset = (target_size - w_new) // 2
    y_offset = (target_size - h_new) // 2
    canvas_final.paste(img_rgb, (x_offset, y_offset))
    return canvas_final

# ==========================================
# PIPELINE DE INSPEÇÃO VISUAL LADO A LADO
# ==========================================
def gerar_comparativo_duplicatas():
    df = pd.read_csv(data_path)
    df = df[df[coluna_classe].between(0, 5)].copy()
    df[coluna_classe] = df[coluna_classe].apply(lambda x: 1 if x > 1 else x)

    # Identificando as quase-duplicatas usando a normalização que criamos antes
    df['texto_normalizado'] = (
        df[coluna_texto]
        .astype(str)
        .str.strip()
        .str.replace(r'\s+', ' ', regex=True)
    )

    # Filtrando apenas os grupos que possuem repetições (duplicatas)
    grupos_duplicados = df.groupby('texto_normalizado').filter(lambda x: len(x) > 1)
    
    if grupos_duplicados.empty:
        print("Nenhuma duplicata encontrada para gerar imagens lado a lado.")
        return

    encontrados = grupos_duplicados.groupby('texto_normalizado')
    print(f"Encontrados {len(encontrados)} grupos de textos repetidos. Gerando comparativos...")

    # Vamos limitar a geração a no máximo 10 pares para não inundar o disco
    for i, (texto_norm, grupo) in enumerate(encontrados):
        if i >= 10: 
            break
        
        # Pegamos as duas primeiras ocorrências desse mesmo texto no dataset
        indices = grupo.index.tolist()
        idx1, idx2 = indices[0], indices[1]
        
        txt1 = grupo.loc[idx1, coluna_texto]
        txt2 = grupo.loc[idx2, coluna_texto]
        cls1 = grupo.loc[idx1, coluna_classe]
        cls2 = grupo.loc[idx2, coluna_classe]

        # Renderiza ambas as imagens usando o seu pipeline exato
        img_pure1 = text_to_img_proporcional(txt1)
        img_pure2 = text_to_img_proporcional(txt2)
        
        if img_pure1 is None or img_pure2 is None:
            continue
            
        yolo_img1 = apply_letterbox(img_pure1)
        yolo_img2 = apply_letterbox(img_pure2)

        # Monta o Plot Lado a Lado usando o Matplotlib
        fig, axes = plt.subplots(1, 2, figsize=(10, 5), facecolor='black')
        
        axes[0].imshow(yolo_img1)
        axes[0].set_title(f"Idx Original: {idx1} | Classe: {cls1}", color='white', fontsize=12)
        axes[0].axis('off')
        
        axes[1].imshow(yolo_img2)
        axes[1].set_title(f"Idx Original: {idx2} | Classe: {cls2}", color='white', fontsize=12)
        axes[1].axis('off')
        
        plt.suptitle(f"Grupo Duplicado #{i+1}", color='white', fontsize=14, weight='bold')
        plt.tight_layout()
        
        # Salva o par correspondente na pasta de saída
        output_file = os.path.join(OUTPUT_DIR, f"par_duplicado_grupo_{i+1}.png")
        plt.savefig(output_file, facecolor=fig.get_facecolor(), edgecolor='none', dpi=150)
        plt.close()
        
        print(f" ➔ Salvo: {output_file}")

    print(f"\n✅ Inspeção concluída! Verifique as imagens geradas na pasta: '{OUTPUT_DIR}'")

if __name__ == "__main__":
    gerar_comparativo_duplicatas()