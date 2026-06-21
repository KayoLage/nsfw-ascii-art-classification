# create_resnet_data.py
import os
import random
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# ==========================================
# CONFIGURAÇÕES GERAIS (GLOBAIS)
# ==========================================
FONTE_PATH = "../unifont-15.0.04.ttf"
BASE_OUTPUT_DIR = "../dataset_resnet"  # Pasta onde o dataset da ResNet será gerado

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
# FUNÇÃO DE RENDERIZAÇÃO NÍTIDA (UNIFONT)
# ==========================================
def text_to_img_proporcional(texto, tamanho_fonte=16):
    linhas = str(texto).splitlines()

    try:
        fonte = ImageFont.truetype(FONTE_PATH, tamanho_fonte, encoding="unic")
    except IOError:
        print(f"Erro: Fonte '{FONTE_PATH}' não encontrada no diretório.")
        return None

    # Descobre o tamanho real de 1 caractere em pixels
    imagem_temp = Image.new("L", (1, 1))
    draw_temp = ImageDraw.Draw(imagem_temp)
    bbox = draw_temp.textbbox((0, 0), "⣿", font=fonte)

    largura_char = bbox[2] - bbox[0]
    ascent, descent = fonte.getmetrics()
    altura_real_linha = ascent + descent

    # Define o tamanho da imagem BASEADO no número de caracteres
    largura_max_chars = max(len(linha) for linha in linhas) if linhas else 0
    largura_img = largura_max_chars * largura_char
    altura_img = len(linhas) * altura_real_linha

    if largura_img == 0 or altura_img == 0:
        return Image.new("L", (32, 32), color=0)

    # Cria o canvas com o tamanho perfeito para o texto aparecer limpo
    imagem = Image.new("L", (largura_img, altura_img), color=0)
    draw = ImageDraw.Draw(imagem)

    # Desenha o texto sem nenhum esmagamento inicial
    for y, line in enumerate(linhas):
        draw.text((0, y * altura_real_linha), line, font=fonte, fill=255)

    return imagem


# ==========================================
# FUNÇÃO PARA CRIAR O SPLIT E SALVAR AS IMAGENS
# ==========================================
def pipeline_preparacao_resnet(data_path, train_ratio, val_ratio, test_ratio):
    print("Carregando o dataset original...")
    df = pd.read_csv(data_path)
    print(f"Total de registros carregados: {len(df)}")

    # Filtro de escopo de classes
    df = df[df[coluna_classe].between(0, 5)].copy()
    df[coluna_classe] = df[coluna_classe].astype(int)
    print(f"Registros dentro do escopo: {len(df)}")

    # Mapeamento binário de classes (Agrupa maiores que 1 na classe 1)
    df[coluna_classe] = df[coluna_classe].apply(lambda x: 1 if x > 1 else x)
    print("Mapeamento binário de classes concluído.")

    # Split Estratificado determinístico baseado no random_state do sample
    train_list, val_list, test_list = [], [], []

    for classe, grupo in df.groupby(coluna_classe):
        grupo_shuffled = grupo.sample(frac=1, random_state=42).reset_index(drop=True)

        n = len(grupo_shuffled)
        n_train = int(n * (train_ratio / 100))
        n_val = int(n * (val_ratio / 100))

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

    # Criação das pastas de destino
    classes_detectadas = sorted([str(c) for c in df_final[coluna_classe].unique()])
    splits = ["train", "val", "test"]
    
    for s in splits:
        for c in classes_detectadas:
            os.makedirs(os.path.join(BASE_OUTPUT_DIR, s, c), exist_ok=True)

    print(f"Estrutura de pastas criada dinamicamente para as classes: {classes_detectadas}")
    print("\nIniciando renderização adaptativa para ResNet (Múltiplos de 32)...")

    caminhos_imagens = []

    # Integração do tqdm para monitorar o andamento da renderização da ResNet
    for idx, row in tqdm(df_final.iterrows(), total=len(df_final), desc="[ResNet] Renderizando Imagens"):
        imagem_nitida = text_to_img_proporcional(row[coluna_texto], tamanho_fonte=16)

        if imagem_nitida is None:
            print("Execução interrompida por falta da fonte.")
            return

        w, h = imagem_nitida.size
        
        # Calcula o próximo múltiplo de 32 para evitar colapso no downsampling convolucional
        new_w = max(32, ((w + 31) // 32) * 32)
        new_h = max(32, ((h + 31) // 32) * 32)
        
        # Insere a arte sobre o canvas sem distorção
        img_resnet = Image.new("L", (new_w, new_h), color=0)
        img_resnet.paste(imagem_nitida, (0, 0))
        img_resnet = img_resnet.convert("RGB")

        split_atual = row["split"]
        classe_atual = str(row[coluna_classe])
        
        # ALTERAÇÃO: Extrai o ID real do CSV e formata com preenchimento de zeros à esquerda (ex: 0010)
        id_real = int(row[coluna_id])
        nome_arquivo = f"img_{id_real:04d}.png"

        caminho_salvamento = os.path.join(BASE_OUTPUT_DIR, split_atual, classe_atual, nome_arquivo)
        img_resnet.save(caminho_salvamento)
        caminhos_imagens.append(caminho_salvamento)

    df_final["caminho_imagem"] = caminhos_imagens
    
    # Descomente se quiser salvar mapeamento
    #df_final.to_csv("mapeamento_final_resnet_splits.csv", index=False)

    # --- RELATÓRIO FINAL ---
    print("\n" + "=" * 50)
    print("Pipeline ResNet executado com sucesso!")
    print(f"Diretório base gerado: '{BASE_OUTPUT_DIR}/'")
    for s in splits:
        print(f"  └─ {s}/")
        for c in classes_detectadas:
            qtd = len(df_final[(df_final["split"] == s) & (df_final[coluna_classe] == int(c))])
            print(f"       └─ Classe {c}: {qtd} imagens")
    print("=" * 50)


# ==========================================
# BLOCO DE EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    # Garante a consistência determinística do split e do embaralhamento global
    set_seed(42)

    # Configuração das proporções do split (Soma deve dar 100)
    TRAIN = 70
    VAL   = 20
    TEST  = 10

    # Configuração dos caminhos de dados
    base_data_dir = '.././data'
    data_path     = f"{base_data_dir}/dataset_final.csv"

    if TRAIN + VAL + TEST != 100:
        print(f"ERRO: A soma dos splits resulta em {TRAIN + VAL + TEST}%, mas deve ser exatamente 100%!")
    else: 
        pipeline_preparacao_resnet(data_path, train_ratio=TRAIN, val_ratio=VAL, test_ratio=TEST)