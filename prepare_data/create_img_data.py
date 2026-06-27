# create_img_data.py
import os
import random
import urllib.request
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# ==============================================================================
# CONFIGURAÇÕES DE PATH E DIMENSÕES
# ==============================================================================
FONTE_PATH = "../unifont-15.0.04.ttf"
URL_FONTE = "http://ftp.riken.jp/GNU/unifont/unifont-15.0.04/unifont-15.0.04.ttf"
RESOLUCAO = 224

data_path = ".././data/dataset_kappa_final.csv"
base_output_dir = f"../dataset_res{RESOLUCAO}"

coluna_texto = "texto"
coluna_classe = "classe"
coluna_id = "id"  # Configuração da coluna de ID original do CSV


# ==========================================
# FUNÇÃO DE REPRODUTIBILIDADE
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


# ==========================================
# SUA FUNÇÃO DE RENDERIZAÇÃO NÍTIDA (UNIFONT)
# ==========================================
def text_to_img_proporcional(texto, tamanho_fonte=16):
    linhas = str(texto).splitlines()

    try:
        fonte = ImageFont.truetype(FONTE_PATH, tamanho_fonte, encoding="unic")
    except IOError:
        print(f"Erro: Fonte '{FONTE_PATH}' não encontrada no diretório.")
        return None

    # 1. Obtém as métricas verticais oficiais da fonte (ascent + descent)
    ascent, descent = fonte.getmetrics()
    altura_real_linha = ascent + descent

    # 2. Obtém a largura da célula monoespaçada usando um caractere comum qualquer
    largura_char = int(fonte.getlength("A"))

    # 3. Calcula as dimensões finais com base na contagem de caracteres e linhas
    largura_max_chars = max(len(linha) for linha in linhas) if linhas else 0
    largura_img = largura_max_chars * largura_char
    altura_img = len(linhas) * altura_real_linha

    if largura_img == 0 or altura_img == 0:
        return Image.new("L", (RESOLUCAO, RESOLUCAO), color=0)

    # 4. Cria a tela com o tamanho exato calculado
    imagem = Image.new("L", (largura_img, altura_img), color=0)
    draw = ImageDraw.Draw(imagem)

    # 5. Renderiza cada linha no grid homogêneo
    for y, line in enumerate(linhas):
        draw.text((0, y * altura_real_linha), line, font=fonte, fill=255)

    return imagem


# ==========================================
# INTERCEPTOR CIENTÍFICO: LETTERBOXING
# ==========================================
def apply_letterbox(img_proporcional, target_size=224):
    """
    Redimensiona a imagem preservando o Aspect Ratio original (Isotrópico)
    e preenche as bordas restantes com fundo preto (Zero Padding).
    """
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
# FUNÇÃO PARA CRIAR O SPLIT E SALVAR AS IMAGENS
# ==========================================
def pipeline_preparacao_yolo():
    print("Carregando o dataset original...")
    df = pd.read_csv(data_path)
    print(f"Total de registros carregados: {len(df)}")
    print(f'Fazendo dataset com resolução: {RESOLUCAO}x{RESOLUCAO}')
    
    df = df[df[coluna_classe].between(0, 5)].copy()
    df[coluna_classe] = df[coluna_classe].astype(int)

    # Mapeamento binário de classes
    df[coluna_classe] = df[coluna_classe].apply(lambda x: 1 if x > 1 else x)

    train_list, val_list, test_list = [], [], []

    for classe, grupo in df.groupby(coluna_classe):
        grupo_shuffled = grupo.sample(frac=1, random_state=42).reset_index(drop=True)
        n = len(grupo_shuffled)
        n_train = int(n * 0.70)
        n_val = int(n * 0.20)

        train_list.append(grupo_shuffled.iloc[:n_train])
        val_list.append(grupo_shuffled.iloc[n_train : n_train + n_val])
        test_list.append(grupo_shuffled.iloc[n_train + n_val :])

    df_train = pd.concat(train_list)
    df_train["split"] = "train"
    df_val = pd.concat(val_list)
    df_val["split"] = "val"
    df_test = pd.concat(test_list)
    df_test["split"] = "test"

    df_final = pd.concat([df_train, df_val, df_test]).reset_index(drop=True)

    splits = ["train", "val", "test"]
    classes = ["0", "1"]
    for s in splits:
        for c in classes:
            os.makedirs(os.path.join(base_output_dir, s, c), exist_ok=True)

    print("\nIniciando renderização isotrópica (Letterbox) e distribuição nas pastas...")
    caminhos_imagens = []

    # Laço com tqdm mapeando as pastas com base no ID original formatado
    for idx, row in tqdm(df_final.iterrows(), total=len(df_final), desc="[YOLO] Renderizando Imagens"):
        img_pure = text_to_img_proporcional(row[coluna_texto], tamanho_fonte=16)

        if img_pure is None:
            print("Execução interrompida por falta da fonte.")
            return

        img_yolo = apply_letterbox(img_pure, target_size=RESOLUCAO)

        split_atual = row["split"]
        classe_atual = str(row[coluna_classe])
        
        # ALTERAÇÃO: Extrai o ID real da linha do dataframe e formata com zeros à esquerda
        id_real = int(row[coluna_id])
        nome_arquivo = f"img_{id_real:04d}.png"

        caminho_salvamento = os.path.join(base_output_dir, split_atual, classe_atual, nome_arquivo)
        img_yolo.save(caminho_salvamento)
        caminhos_imagens.append(caminho_salvamento)

    df_final["caminho_imagem"] = caminhos_imagens

    # Descomente se quiser salvar mapeamento
    #df_final.to_csv("mapeamento_final_yolo_splits.csv", index=False)
    
    print("\n" + "=" * 50 + "\n🚀 Pipeline Executado!\n" + "=" * 50)


if __name__ == "__main__":
    # Garante reprodutibilidade
    set_seed(42)
    
    # Executa o download da fonte caso não exista no diretório superior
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
            
    pipeline_preparacao_yolo()