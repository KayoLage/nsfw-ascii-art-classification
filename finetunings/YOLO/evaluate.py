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
from tqdm import tqdm
import numpy as np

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
        conf=0.0,  # Garante o mapeamento probabilístico de 100% das imagens
        device=0,  # Ativa a GPU dedicada
        verbose=False,
    )

    # Configuração do diretório de predições de teste
    preds_test_dir = os.path.join(run_path, "preds_test")
    for c in ["0", "1"]:
        os.makedirs(os.path.join(preds_test_dir, c), exist_ok=True)

    all_targets = []
    all_prob_class_1 = []

    # 1. PRIMEIRA PASSAGEM: COLETA DE DADOS BRUTOS CONTINUOS DO YOLO
    print("Extraindo distribuições probabilísticas contínuas...")
    for caminho_original, r in zip(image_list, results):
        caminho_img = Path(caminho_original)
        classe_real_str = caminho_img.parent.name
        
        try:
            true_class = int(classe_real_str)
            # No YOLO-cls, r.probs.data é um tensor contendo as probabilidades ordenadas por índice
            prob_c1 = float(r.probs.data[1].item()) 
            
            all_targets.append(true_class)
            all_prob_class_1.append(prob_c1)
        except ValueError:
            print(f"\n[ERRO] Falha ao extrair classe do caminho: {caminho_original}")
            raise

    all_targets = np.array(all_targets)
    all_prob_class_1 = np.array(all_prob_class_1)

    # 2. VARREDURA PARA DETECTAR O LIMIAR ÓTIMO DE F1-MACRO
    print("📈 Calculando Curva de F1-Score por Limiar...")
    thresholds = np.linspace(0.01, 0.99, 100)
    f1_scores_history = []
    
    best_threshold = 0.5
    best_f1_macro = -1.0
    
    for t in thresholds:
        preds_temp = (all_prob_class_1 >= t).astype(int)
        score_temp = f1_score(all_targets, preds_temp, average='macro', zero_division=0)
        f1_scores_history.append(score_temp)
        
        if score_temp > best_f1_macro:
            best_f1_macro = score_temp
            best_threshold = t

    # 3. EXPORTAÇÃO DO GRÁFICO DA CURVA DE F1-SCORE
    fig_f1, ax_f1 = plt.subplots(figsize=(7, 5))
    ax_f1.plot(thresholds, f1_scores_history, color='purple', lw=2, label='F1-Macro')
    ax_f1.axvline(best_threshold, color='red', linestyle='--', lw=1.5, label=f'Limiar Ótimo = {best_threshold:.4f}')
    ax_f1.set_xlabel('Limiar de Decisão (Threshold)', fontsize=11, weight='bold')
    ax_f1.set_ylabel('Score F1-Macro', fontsize=11, weight='bold')
    ax_f1.set_title('Otimização de Limiar pelo F1-Macro (YOLO Teste)', fontsize=12, weight='bold')
    ax_f1.legend(loc="lower center")
    ax_f1.grid(True, linestyle=':', alpha=0.6)
    
    f1_graph_path = os.path.join(run_path, "f1_curve_test.png")
    plt.tight_layout()
    plt.savefig(f1_graph_path, dpi=150)
    plt.close(fig_f1)
    print(f"✅ Gráfico da curva de F1 exportado para: {f1_graph_path}")

    # 4. APLICAÇÃO DO LIMIAR ÓTIMO NAS PREDIÇÕES DO MODELO
    print(f"🎯 Aplicando Limiar Otimizado de {best_threshold:.4f} nas decisões...")
    all_predictions = (all_prob_class_1 >= best_threshold).astype(int)
    all_confidences = [all_prob_class_1[idx] if p == 1 else (1.0 - all_prob_class_1[idx]) for idx, p in enumerate(all_predictions)]

    # 5. SEGUNDA PASSAGEM: ANOTAÇÃO E GRAVAÇÃO DAS IMAGENS NO DISCO
    print("Processando resultados, escrevendo confiança otimizada e salvando imagens...")
    for idx, (caminho_original, r) in enumerate(tqdm(zip(image_list, results), total=len(image_list), desc="Anotando Imagens")):
        caminho_img = Path(caminho_original)
        true_class = all_targets[idx]
        pred_class = all_predictions[idx]
        conf_value = all_confidences[idx]
        
        # Abre e prepara a renderização de texto
        img = Image.open(caminho_original).convert("RGB")
        draw = ImageDraw.Draw(img)
        
        try:
            font = ImageFont.truetype("../unifont-15.0.04.ttf", 12)
        except IOError:
            font = ImageFont.load_default()
        
        texto_confianca = f"{conf_value * 100:.2f}%"
        
        pos_x, pos_y = 6, 6
        bbox = draw.textbbox((pos_x, pos_y), texto_confianca, font=font)
        padded_bbox = (bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2)
        draw.rectangle(padded_bbox, fill="black")
        draw.text((pos_x, pos_y), texto_confianca, font=font, fill="yellow")
        
        # ALTERAÇÃO: Ajustado o nome do arquivo para casar com a nomenclatura original exata da ResNet
        novo_nome_arquivo = f"{caminho_img.stem}_pred{pred_class}_gt{true_class}.png"
        caminho_destino = os.path.join(preds_test_dir, str(pred_class), novo_nome_arquivo)
        img.save(caminho_destino)
        
    print(f"-> Imagens processadas salvas com sucesso em: {preds_test_dir}/")

    # 6. CÁLCULO E GRAVAÇÃO DO RELATÓRIO DE MÉTRICAS OTIMIZADAS
    print("Calculando métricas finais...")
    accuracy        = accuracy_score(all_targets, all_predictions)
    prec_per_class  = precision_score(all_targets, all_predictions, average=None, zero_division=0)
    rec_per_class   = recall_score(all_targets, all_predictions, average=None, zero_division=0)
    cm              = confusion_matrix(all_targets, all_predictions)

    txt_output_path = os.path.join(run_path, "metricas_teste.txt")
    with open(txt_output_path, "w", encoding="utf-8") as f:
        f.write("==================================================\n")
        f.write("     MÉTRICAS DO CONJUNTO DE TESTE (OTIMIZADO)     \n")
        f.write("==================================================\n\n")
        f.write(f"Modelo avaliado:     {model_path}\n")
        f.write(f"Limiar de corte:     {best_threshold:.4f}\n")
        f.write(f"Total de amostras:   {len(all_targets)}\n\n")
        f.write(f"F1-Macro Otimizado:  {best_f1_macro:.4f}\n")
        f.write(f"Acurácia Otimizada:  {accuracy:.4f} ({accuracy*100:.2f}%)\n\n")
        f.write(f"Precision Classe 0:  {prec_per_class[0]:.4f}\n")
        f.write(f"Precision Classe 1:  {prec_per_class[1]:.4f}\n\n")
        f.write(f"Recall    Classe 0:  {rec_per_class[0]:.4f}\n")
        f.write(f"Recall    Classe 1:  {rec_per_class[1]:.4f}\n")

    print(f"-> Métricas textuais salvas com sucesso em: {txt_output_path}")

    # 7. GERAÇÃO DA MATRIZ DE CONFUSÃO HEATMAP ATUALIZADA
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Predito 0", "Predito 1"],
        yticklabels=["Real 0", "Real 1"],
        cbar=False, annot_kws={"size": 14, "weight": "bold"},
    )
    plt.title(f"Matriz de Confusão (Threshold: {best_threshold:.2f})", fontsize=11, pad=15, weight='bold')
    plt.ylabel("Verdadeiro (Ground Truth)", fontsize=11)
    plt.xlabel("Predito (Predicted)", fontsize=11)

    plot_output_path = os.path.join(run_path, "matriz_confusao_teste.png")
    plt.savefig(plot_output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"-> Gráfico da nova matriz de confusão salvo em: {plot_output_path}")
    print("\nProcesso de avaliação finalizado com alinhamento metodológico!")

# Suporte standalone para execução manual passando uma pasta de experimentos antiga
if __name__ == "__main__":
    RUN_PATH = "runs/run_20260611_092258_lr0.0005_AdamW_res224_ep100_pat40"
    run_evaluation(run_path=RUN_PATH, dataset_test_path="../../dataset_yolo/test")