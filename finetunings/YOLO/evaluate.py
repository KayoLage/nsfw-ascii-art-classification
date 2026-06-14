# evaluate.py

import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from ultralytics import YOLO

def run_evaluation(run_path, dataset_test_path="../../dataset_yolo/test", imgsz=224):
    # Busca prioritária pelo peso recordista de F1, com fallback para o best.pt nativo
    model_path = os.path.join(run_path, "weights", "best_f1.pt")
    if not os.path.exists(model_path):
        model_path = os.path.join(run_path, "weights", "best.pt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Erro: Nenhum arquivo de pesos válido encontrado em '{run_path}/weights/'")
    if not os.path.exists(dataset_test_path):
        raise FileNotFoundError(f"Erro: A pasta de teste '{dataset_test_path}' não foi encontrada.")

    print(f"\n--- Iniciando Avaliação no Conjunto de TESTE ---")
    print(f"Carregando pesos de: {model_path}")

    model = YOLO(model_path)
    image_list = [str(p) for p in Path(dataset_test_path).rglob("*.png")]
    print(f"Encontradas {len(image_list)} imagens no split de teste.")

    print("Rodando predições na GPU...")
    results = model.predict(
        source=image_list,
        imgsz=imgsz,
        conf=0.0,  # Garante a classificação de 100% das imagens
        device=0,  # Ativa a RTX 5090
        verbose=False,
    )

    # Configuração do diretório de predições de teste
    preds_test_dir = os.path.join(run_path, "preds_test")
    for c in ["0", "1"]:
        os.makedirs(os.path.join(preds_test_dir, c), exist_ok=True)

    y_true = []
    y_pred = []

    print("Processando resultados, escrevendo confiança na imagem e salvando...")
    for caminho_original, r in zip(image_list, results):
        caminho_img = Path(caminho_original)
        classe_real_str = caminho_img.parent.name

        try:
            true_class = int(classe_real_str)
            pred_class = int(r.probs.top1)       # Índice da classe predita
            conf_value = float(r.probs.top1conf) # Confiança (0.0 a  1.0)
            
            y_true.append(true_class)
            y_pred.append(pred_class)
            
            # 1. Abre a imagem de teste original e força conversão para RGB para aceitar escrita colorida
            img = Image.open(caminho_original).convert("RGB")
            draw = ImageDraw.Draw(img)
            
            # Tentativa de carregar uma fonte TrueType para melhor definição, com fallback seguro do sistema
            try:
                font = ImageFont.truetype("../unifont-15.0.04.ttf", 12)
            except IOError:
                font = ImageFont.load_default()
            
            # Texto formatado da confiança
            texto_confianca = f"{conf_value * 100:.2f}%"
            
            # Desenha uma pequena caixa preta de fundo para isolar o texto do Braille e garantir legibilidade
            pos_x, pos_y = 6, 6
            bbox = draw.textbbox((pos_x, pos_y), texto_confianca, font=font)
            # Adiciona uma margem pequena (padding) na caixa de fundo
            padded_bbox = (bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2)
            draw.rectangle(padded_bbox, fill="black")
            
            # Escreve a confiança em amarelo diretamente nos pixels da imagem
            draw.text((pos_x, pos_y), texto_confianca, font=font, fill="yellow")
            
            # 2. Monta o nome do arquivo com o Ground Truth e Predição estritamente na string do nome
            novo_nome_arquivo = f"{caminho_img.stem}_true_{true_class}_pred_{pred_class}.png"
            
            # Determina o destino baseado na decisão do modelo
            caminho_destino = os.path.join(preds_test_dir, str(pred_class), novo_nome_arquivo)
            
            # Grava a imagem modificada no disco
            img.save(caminho_destino)
            
        except ValueError:
            print(f"\n[ERRO] Falha ao extrair classe numérica do caminho: {caminho_original}")
            raise
        
    print(f"-> Imagens processadas com texto de confiança injetado salvas em: {preds_test_dir}/")

    # Cálculo das Métricas Finais
    print("Calculando métricas...")
    f1_macro        = f1_score(y_true, y_pred, average="macro", zero_division=0)
    accuracy        = accuracy_score(y_true, y_pred)
    prec_per_class  = precision_score(y_true, y_pred, average=None, zero_division=0)
    rec_per_class   = recall_score(y_true, y_pred, average=None, zero_division=0)
    cm              = confusion_matrix(y_true, y_pred)

    # Salva o relatório TXT
    txt_output_path = os.path.join(run_path, "metricas_teste.txt")
    with open(txt_output_path, "w", encoding="utf-8") as f:
        f.write("==================================================\n")
        f.write("          MÉTRICAS DO CONJUNTO DE TESTE           \n")
        f.write("==================================================\n\n")
        f.write(f"Modelo avaliado: {model_path}\n")
        f.write(f"Total de amostras avaliadas: {len(y_true)}\n\n")
        f.write(f"F1-Macro:            {f1_macro:.4f}\n")
        f.write(f"Acurácia:            {accuracy:.4f} ({accuracy*100:.2f}%)\n\n")
        f.write(f"Precision Classe 0:  {prec_per_class[0]:.4f}\n")
        f.write(f"Precision Classe 1:  {prec_per_class[1]:.4f}\n\n")
        f.write(f"Recall    Classe 0:  {rec_per_class[0]:.4f}\n")
        f.write(f"Recall    Classe 1:  {rec_per_class[1]:.4f}\n")

    print(f"-> Métricas textuais salvas com sucesso em: {txt_output_path}")

    # 6. Gera e salva o gráfico da Matriz de Confusão
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Predito 0", "Predito 1"],
        yticklabels=["Real 0", "Real 1"],
        cbar=False, annot_kws={"size": 14, "weight": "bold"},
    )
    plt.title("Matriz de Confusão - Dataset de Teste", fontsize=12, pad=15)
    plt.ylabel("Verdadeiro", fontsize=11)
    plt.xlabel("Predito", fontsize=11)

    plot_output_path = os.path.join(run_path, "matriz_confusao_teste.png")
    plt.savefig(plot_output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"-> Gráfico da matriz de confusão salvo em: {plot_output_path}")
    print("\nProcesso de avaliação finalizado!")

# Suporte standalone para execução manual passando uma pasta de experimentos antiga
if __name__ == "__main__":
    RUN_PATH = "runs/run_20260611_092258_lr0.0005_AdamW_res224_ep100_pat40"
    run_evaluation(run_path=RUN_PATH, dataset_test_path="../../dataset_yolo/test")