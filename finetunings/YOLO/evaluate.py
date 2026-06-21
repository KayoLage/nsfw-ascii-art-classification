# evaluate.py

import os
import json
import random
from pathlib import Path
import numpy as np
import torch
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from ultralytics import YOLO
from tqdm import tqdm

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# =========================================================================
# 📊 AVALIAÇÃO CEGA NO TESTE (LIMIAR FIXO 0.5)
# =========================================================================
def run_evaluation(run_path, dataset_test_path, target_threshold=0.5, imgsz=224):
    
    # Pega o melhor modelo保存 pelo nosso validador customizado (best_f1.pt)
    model_path = os.path.join(run_path, "weights", "best_f1.pt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Erro: Nenhum arquivo de pesos válido encontrado em '{run_path}/weights/'")

    print(f"\n--- Executando Avaliação Definitiva no Conjunto de TESTE (F1-Macro Otimizado) ---")
    print(f"Aplicando Limiar Fixo: {target_threshold:.4f}")

    model = YOLO(model_path)
    
    # Mapeia recursivamente os splits de teste (pastas 0 e 1)
    glob_test = os.path.join(dataset_test_path, "**", "*.*")
    
    # Execução em streaming nativo direto na GPU
    results = model.predict(source=str(glob_test), imgsz=imgsz, conf=0.0, device=0, stream=True, verbose=False)

    preds_test_dir = os.path.join(run_path, "preds_test")
    for c in ["0", "1"]:
        os.makedirs(os.path.join(preds_test_dir, c), exist_ok=True)

    all_targets = []
    all_prob_class_1 = []
    amostras_info = []

    # Laço que consome o gerador e força a execução do predict na GPU
    for r in results:
        caminho_img = Path(r.path)
        classe_real_str = caminho_img.parent.name
        try:
            tc = int(classe_real_str)
            p1 = float(r.probs.data[1].item())
            all_targets.append(tc)
            all_prob_class_1.append(p1)
            amostras_info.append((str(caminho_img), tc, p1))
        except ValueError:
            continue

    if len(all_targets) == 0:
        raise ValueError(f"Erro Crítico: Nenhuma imagem encontrada no diretório de teste usando o padrão: {glob_test}")

    # Limpeza preventiva de VRAM da GPU antes das operações de plotagem em CPU
    del model
    torch.cuda.empty_cache()

    all_targets = np.array(all_targets)
    all_prob_class_1 = np.array(all_prob_class_1)

    # Decisão baseada no limiar clássico de 0.5
    all_predictions = (all_prob_class_1 >= target_threshold).astype(int)
    all_confidences = [all_prob_class_1[idx] if p == 1 else (1.0 - all_prob_class_1[idx]) for idx, p in enumerate(all_predictions)]

    # Salvando os PNGs anotados em CPU via PIL
    for idx, (caminho_original, true_class, prob_c1) in enumerate(tqdm(amostras_info, desc="Anotando Imagens de Teste")):
        pred_class = all_predictions[idx]
        conf_value = all_confidences[idx]
        caminho_img = Path(caminho_original)
        
        img = Image.open(caminho_original).convert("RGB")
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("../unifont-15.0.04.ttf", 12)
        except IOError:
            font = ImageFont.load_default()
        
        texto_confianca = f"{conf_value * 100:.2f}%"
        bbox = draw.textbbox((6, 6), texto_confianca, font=font)
        padded_bbox = (bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2)
        draw.rectangle(padded_bbox, fill="black")
        draw.text((6, 6), texto_confianca, font=font, fill="yellow")
        
        novo_nome_arquivo = f"{caminho_img.stem}_pred{pred_class}_gt{true_class}.png"
        img.save(os.path.join(preds_test_dir, str(pred_class), novo_nome_arquivo))

    # Métricas finais para o relatório científico
    accuracy = accuracy_score(all_targets, all_predictions)
    f1_macro = f1_score(all_targets, all_predictions, average='macro', zero_division=0)
    prec_per_class = precision_score(all_targets, all_predictions, average=None, zero_division=0)
    rec_per_class = recall_score(all_targets, all_predictions, average=None, zero_division=0)
    cm = confusion_matrix(all_targets, all_predictions)

    metrics_json_dict = {
        "experiment_type": "F1_Macro_Optimized",
        "total_test_samples": int(len(all_targets)),
        "fixed_threshold": float(target_threshold),
        "f1_macro": float(f1_macro),
        "accuracy": float(accuracy),
        "precision_class_0": float(prec_per_class[0]),
        "precision_class_1": float(prec_per_class[1]),
        "recall_class_0": float(rec_per_class[0]),
        "recall_class_1": float(rec_per_class[1])
    }
    
    with open(os.path.join(run_path, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_json_dict, f, indent=4)

    with open(os.path.join(run_path, "metricas_teste.txt"), "w", encoding="utf-8") as f:
        f.write(f"==================================================\n")
        f.write(f"    MÉTRICAS DE TESTE - FOCO: F1-MACRO OTIMIZADO  \n")
        f.write(f"==================================================\n\n")
        f.write(f"Limiar de corte aplicado: {target_threshold:.4f}\n")
        f.write(f"F1-Macro Alcançado:       {f1_macro:.4f}\n")
        f.write(f"Acurácia Global:          {accuracy*100:.2f}%\n\n")
        f.write(f"Precision Classe 0:       {prec_per_class[0]:.4f} | Classe 1: {prec_per_class[1]:.4f}\n")
        f.write(f"Recall    Classe 0:       {rec_per_class[0]:.4f} | Classe 1: {rec_per_class[1]:.4f}\n")

    # =========================================================================
    # 🖼️ MATRIZ DE CONFUSÃO MINIMALISTA (PADRÃO ARTIGO)
    # =========================================================================
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4.5)) # Ajuste leve na proporção para manter os blocos quadrados
    
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues", 
        xticklabels=["Pred 0", "Pred 1"], 
        yticklabels=["Real 0", "Real 1"], 
        cbar=False, 
        annot_kws={"size": 14, "weight": "bold"}, 
        ax=ax_cm
    )

    # Remove os títulos e as descrições redundantes dos eixos textuais
    ax_cm.set_title("")
    ax_cm.set_xlabel("")
    ax_cm.set_ylabel("")

    plt.tight_layout()
    plt.savefig(os.path.join(run_path, "matriz_confusao_teste.png"), dpi=300, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    RUN_PATH = "runs/run_20260616_120614_yolo26x_freeze2_res224_MELHOR"
    run_evaluation(run_path=RUN_PATH, dataset_test_path="../../dataset_yolo_res224/test", target_threshold=0.5)