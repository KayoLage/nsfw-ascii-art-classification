# create_img_data.py
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# Importa a função centralizada que gerencia o Cache JSON automaticamente
from gen_data_split import gen_splits_ids

# ==============================================================================
# CONFIGURAÇÕES DE PATH E DIMENSÕES
# ==============================================================================
FONTE_PATH = "../unifont-15.0.04.ttf"
RESOLUCAO = None  # Defina como None, 0 ou negativo para manter a resolução original

# Define dinamicamente o nome da pasta de saída com base na resolução
if RESOLUCAO is None or RESOLUCAO <= 0:
    base_output_dir = "../dataset_resOriginal"
else:
    base_output_dir = f"../dataset_res{RESOLUCAO}"

data_path = ".././data/dataset_kappa_1vote.csv"

coluna_texto = "texto"
coluna_classe = "classe"
coluna_id = "id"

TRAIN_FRAC = 0.7
VAL_FRAC   = 0.2
TEST_FRAC  = 0.1


# ==========================================
# RENDERIZAÇÃO NÍTIDA (UNIFONT)
# ==========================================
def text_to_img_proporcional(texto, tamanho_fonte=16):
    linhas = str(texto).splitlines()
    try:
        fonte = ImageFont.truetype(FONTE_PATH, tamanho_fonte, encoding="unic")
    except IOError:
        print(f"Erro: Fonte '{FONTE_PATH}' não encontrada no diretório.")
        return None

    ascent, descent = fonte.getmetrics()
    altura_real_linha = ascent + descent
    largura_char = int(fonte.getlength("A"))

    largura_max_chars = max(len(line) for line in linhas) if linhas else 0
    largura_img = largura_max_chars * largura_char
    altura_img = len(linhas) * altura_real_linha

    if largura_img == 0 or altura_img == 0:
        # Fallback de segurança caso a resolução seja inválida/None
        fallback_res = RESOLUCAO if (RESOLUCAO is not None and RESOLUCAO > 0) else 224
        return Image.new("L", (fallback_res, fallback_res), color=0)

    imagem = Image.new("L", (largura_img, altura_img), color=0)
    draw = ImageDraw.Draw(imagem)

    for y, line in enumerate(linhas):
        draw.text((0, y * altura_real_linha), line, font=fonte, fill=255)

    return imagem


# ==========================================
# LETTERBOXING ISOTRÓPICO
# ==========================================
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
# PIPELINE DE PREPARAÇÃO SINCRONIZADO
# ==========================================
def pipeline_preparacao_imgs():
    
    if os.path.exists(base_output_dir):
        print(f"O diretório '{base_output_dir}' já existe. Nada a fazer.")
        return
    
    print("Recuperando a partição de IDs (Via Cache JSON ou Regeração)...")
    train_ids, val_ids, test_ids = gen_splits_ids(
        data_path=data_path,
        train_size=TRAIN_FRAC,
        val_size=VAL_FRAC,
        test_size=TEST_FRAC
    )

    # Criação do dicionário mapeador O(1) com base no JSON/Split central
    id_to_split = {i: "train" for i in train_ids}
    id_to_split.update({i: "val" for i in val_ids})
    id_to_split.update({i: "test" for i in test_ids})

    print("Carregando o dataset original...")
    df = pd.read_csv(data_path)
    
    if RESOLUCAO is None or RESOLUCAO <= 0:
        print('Fazendo dataset com a resolução proporcional original (Sem Letterbox)')
    else:
        print(f'Fazendo dataset com resolução quadrada fixa: {RESOLUCAO}x{RESOLUCAO}')
    
    # Higienização estrita idêntica
    df = df.dropna(subset=[coluna_texto, coluna_classe, coluna_id])
    df[coluna_id] = df[coluna_id].astype(int)
    df[coluna_classe] = df[coluna_classe].astype(int)
    df = df[df[coluna_classe].between(0, 5)].copy()
    df[coluna_classe] = df[coluna_classe].apply(lambda x: 1 if x > 1 else x)

    # Filtra mantendo rigorosamente apenas os IDs do Cache JSON
    df = df[df[coluna_id].isin(id_to_split.keys())].copy()

    for s in ["train", "val", "test"]:
        for c in ["0", "1"]:
            os.makedirs(os.path.join(base_output_dir, s, c), exist_ok=True)

    print("\nIniciando processamento das imagens e distribuição nas pastas...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Renderizando Imagens"):
        img_pure = text_to_img_proporcional(row[coluna_texto], tamanho_fonte=16)

        if img_pure is None:
            print("Execução interrompida por falta da fonte.")
            return

        # Condicional para aplicar Letterbox ou manter a resolução original
        if RESOLUCAO is None or RESOLUCAO <= 0:
            img_final = img_pure.convert("RGB")
        else:
            img_final = apply_letterbox(img_pure, target_size=RESOLUCAO)

        id_real = int(row[coluna_id])
        split_atual = id_to_split[id_real]
        classe_atual = str(row[coluna_classe])
        
        nome_arquivo = f"img_{id_real:04d}.png"
        caminho_salvamento = os.path.join(base_output_dir, split_atual, classe_atual, nome_arquivo)
        img_final.save(caminho_salvamento)

    sucesso_msg = "Imagens Originais Salvas" if (RESOLUCAO is None or RESOLUCAO <= 0) else "Imagens Quadradas com Letterbox"
    print("\n" + "=" * 50 + f"\n🚀 {sucesso_msg} Finalizadas com Sucesso!\n" + "=" * 50)


if __name__ == "__main__":
    pipeline_preparacao_imgs()