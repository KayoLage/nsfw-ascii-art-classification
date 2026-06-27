# create_imgOri_data.py

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# Importa a função centralizada que gerencia o Cache JSON automaticamente
from gen_data_split import gen_splits_ids

# ==============================================================================
# CONFIGURAÇÕES DE PATH E DIRETÓRIO (DINÂMICO)
# ==============================================================================
FONTE_PATH = "../unifont-15.0.04.ttf"
data_path = ".././data/dataset_kappa_final.csv"
base_output_dir = "../dataset_resOriginal"

coluna_texto = "texto"
coluna_classe = "classe"
coluna_id = "id"

TRAIN_FRAC = 0.7
VAL_FRAC   = 0.2
TEST_FRAC  = 0.1


# ==========================================
# RENDERIZAÇÃO NÍTIDA PROPORCIONAL E DIRETA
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
        return Image.new("RGB", (224, 224), color=(0, 0, 0))

    imagem = Image.new("L", (largura_img, altura_img), color=0)
    draw = ImageDraw.Draw(imagem)

    for y, line in enumerate(linhas):
        draw.text((0, y * altura_real_linha), line, font=fonte, fill=255)

    return imagem.convert("RGB")


# ==========================================
# PIPELINE DE PREPARAÇÃO SINCRONIZADO
# ==========================================
def pipeline_preparacao_imgs():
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

    print("\nIniciando renderização nativa e distribuição nas pastas...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Renderizando Imagens"):
        img_pure = text_to_img_proporcional(row[coluna_texto], tamanho_fonte=16)

        if img_pure is None:
            print("Execução interrompida por falta da fonte.")
            return

        id_real = int(row[coluna_id])
        split_atual = id_to_split[id_real]
        classe_atual = str(row[coluna_classe])
        
        nome_arquivo = f"img_{id_real:04d}.png"
        caminho_salvamento = os.path.join(base_output_dir, split_atual, classe_atual, nome_arquivo)
        img_pure.save(caminho_salvamento)

    print("\n" + "=" * 50 + "\n🚀 Imagens com Resolução Original Sincronizadas com Sucesso!\n" + "=" * 50)


if __name__ == "__main__":
    pipeline_preparacao_imgs()