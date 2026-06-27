# create_img_data.py
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import urllib.request
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from set_global_seed import set_global_seed, SEED_GLOBAL

# ==============================================================================
# CONFIGURAÇÕES DE PATH E DIMENSÕES
# ==============================================================================
FONTE_PATH = "../unifont-15.0.04.ttf"
URL_FONTE = "http://ftp.riken.jp/GNU/unifont/unifont-15.0.04/unifont-15.0.04.ttf"
RESOLUCAO = 224

data_path = ".././data/dataset_kappa_final.csv"
base_output_dir = f"../dataset2_res{RESOLUCAO}"

coluna_texto = "texto"
coluna_classe = "classe"
coluna_id = "id"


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

    largura_max_chars = max(len(linha) for linha in linhas) if linhas else 0
    largura_img = largura_max_chars * largura_char
    altura_img = len(linhas) * altura_real_linha

    if largura_img == 0 or altura_img == 0:
        return Image.new("L", (RESOLUCAO, RESOLUCAO), color=0)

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
def pipeline_preparacao_yolo(seed=SEED_GLOBAL):
    print("Carregando o dataset original...")
    df = pd.read_csv(data_path)
    print(f"Total de registros carregados: {len(df)}")
    print(f'Fazendo dataset com resolução: {RESOLUCAO}x{RESOLUCAO}')
    
    df = df[df[coluna_classe].between(0, 5)].copy()
    df[coluna_classe] = df[coluna_classe].astype(int)

    # Mapeamento binário de classes
    df[coluna_classe] = df[coluna_classe].apply(lambda x: 1 if x > 1 else x)
    df = df.dropna(subset=[coluna_texto, coluna_classe, coluna_id])

    # Divisão em cascata rigorosamente idêntica ao create_txt_data
    train_df, temp_df = train_test_split(
        df, 
        test_size=(0.1 + 0.2), 
        random_state=seed, 
        stratify=df[coluna_classe]
    )
    
    relative_test_ratio = 0.1 / (0.1 + 0.2)
    val_df, test_df = train_test_split(
        temp_df, 
        test_size=relative_test_ratio, 
        random_state=seed, 
        stratify=temp_df[coluna_classe]
    )

    train_df = train_df.copy()
    train_df["split"] = "train"
    val_df = val_df.copy()
    val_df["split"] = "val"
    test_df = test_df.copy()
    test_df["split"] = "test"

    df_final = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)

    splits = ["train", "val", "test"]
    classes = ["0", "1"]
    for s in splits:
        for c in classes:
            os.makedirs(os.path.join(base_output_dir, s, c), exist_ok=True)

    print("\nIniciando renderização isotrópica (Letterbox) e distribuição nas pastas...")
    caminhos_imagens = []

    for idx, row in tqdm(df_final.iterrows(), total=len(df_final), desc="[YOLO] Renderizando Imagens"):
        img_pure = text_to_img_proporcional(row[coluna_texto], tamanho_fonte=16)

        if img_pure is None:
            print("Execução interrompida por falta da fonte.")
            return

        img_yolo = apply_letterbox(img_pure, target_size=RESOLUCAO)

        split_atual = row["split"]
        classe_atual = str(row[coluna_classe])
        
        id_real = int(row[coluna_id])
        nome_arquivo = f"img_{id_real:04d}.png"

        caminho_salvamento = os.path.join(base_output_dir, split_atual, classe_atual, nome_arquivo)
        img_yolo.save(caminho_salvamento)
        caminhos_imagens.append(caminho_salvamento)

    df_final["caminho_imagem"] = caminhos_imagens
    print("\n" + "=" * 50 + "\n🚀 Pipeline Executado com Sucesso Sincronizado!\n" + "=" * 50)


if __name__ == "__main__":
    set_global_seed(absolute_determinism=False)
    
    if not os.path.exists(FONTE_PATH):
        print(f"Baixando a fonte GNU Unifont ({FONTE_PATH})...")
        try:
            opener = urllib.request.build_opener()
            opener.addheaders = [("User-agent", "Mozilla/5.0")]
            urllib.request.install_opener(opener)
            urllib.request.urlretrieve(URL_FONTE, FONTE_PATH)
            print("Download concluído com sucesso!")
        except Exception as e:
            print(f"Erro ao baixar automaticamente: {e}")
            print("Por favor, baixe o arquivo manualmente e coloque nesta pasta.")
            
    pipeline_preparacao_yolo(seed=SEED_GLOBAL)