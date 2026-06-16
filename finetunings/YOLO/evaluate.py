# evaluate.py

import os
import json
import random
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import seaborn as sns  # ✅ Corrigido: Import limpo do Seaborn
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
# 🔍 CALIBRAÇÃO DO LIMIAR ÓTIMO SENSÍVEL APENAS NA VALIDAÇÃO (ESTRATÉGIA B)
# =========================================================================
def find_optimal_threshold(model_path, dataset_val_path, imgsz=224, run_path=""):
    print("\n🔍 [Estratégia B] Calibrando limiar de decisão no conjunto de VALIDAÇÃO...")
    model = YOLO(model_path)
    
    # 🎯 Solução Padrão Coringa: Força o YOLO a minerar recursivamente as pastas de classes
    glob_val = os.path.join(dataset_val_path, "**", "*.*")
    
    # Execução em streaming nativo mapeando imagem por imagem na GPU
    results = model.predict(source=str(glob_val), imgsz=imgsz, conf=0.0, device=0, stream=True, verbose=False)
    
    all_targets = []
    all_prob_class_1 = []
    
    for r in results:
        caminho_img = Path(r.path)
        classe_real_str = caminho_img.parent.name
        try:
            all_targets.append(int(classe_real_str))
            all_prob_class_1.append(float(r.probs.data[1].item()))
        except ValueError:
            continue

    all_targets = np.array(all_targets)
    all_prob_class_1 = np.array(all_prob_class_1)
    
    if len(all_targets) == 0:
        raise ValueError(f"Erro Crítico: Nenhuma imagem encontrada no diretório de validação usando o padrão: {glob_val}")
    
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

    fig_f1, ax_f1 = plt.subplots(figsize=(7, 5))
    ax_f1.plot(thresholds, f1_scores_history, color='purple', lw=2, label='F1-Macro (Val)')
    ax_f1.axvline(best_threshold, color='red', linestyle='--', lw=1.5, label=f'Limiar Calibrado = {best_threshold:.4f}')
    ax_f1.set_xlabel('Limiar de Decisão (Threshold)', fontsize=11, weight='bold')
    ax_f1.set_ylabel('Score F1-Macro', fontsize=11, weight='bold')
    ax_f1.set_title('Otimização de Limiar no Split de Validação', fontsize=12, weight='bold')
    ax_f1.legend(loc="lower center")
    ax_f1.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(os.path.join(run_path, "f1_curve_validation.png"), dpi=150)
    plt.close(fig_f1)
    
    print(f"🎯 Limiar ótimo fixado pela validação: {best_threshold:.4f} (F1-Macro: {best_f1_macro:.4f})")
    
    del model
    torch.cuda.empty_cache()
    return best_threshold


# =========================================================================
# 📊 AVALIAÇÃO CEGA NO TESTE (ZERO DATA LEAKAGE)
# =========================================================================
def run_evaluation(run_path, dataset_test_path, target_threshold, strategy_name, imgsz=224):
    model_path = os.path.join(run_path, "weights", "best_f1.pt")
    if not os.path.exists(model_path):
        model_path = os.path.join(run_path, "weights", "best.pt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Erro: Nenhum arquivo de pesos válido encontrado em '{run_path}/weights/'")

    print(f"\n--- Executando Avaliação Definitiva no Conjunto de TESTE ({strategy_name}) ---")
    print(f"Aplicando Limiar Fixo: {target_threshold:.4f}")

    model = YOLO(model_path)
    
    # 🎯 Solução Padrão Coringa: Mapeia recursivamente os splits de teste (pastas 0 e 1)
    glob_test = os.path.join(dataset_test_path, "**", "*.*")
    
    results = model.predict(source=str(glob_test), imgsz=imgsz, conf=0.0, device=0, stream=True, verbose=False)

    preds_test_dir = os.path.join(run_path, "preds_test")
    for c in ["0", "1"]:
        os.makedirs(os.path.join(preds_test_dir, c), exist_ok=True)

    all_targets = []
    all_prob_class_1 = []
    amostras_info = []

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

    # Limpeza preventiva de VRAM da GPU antes das operações pesadas de plotagem em disco
    del model
    torch.cuda.empty_cache()

    all_targets = np.array(all_targets)
    all_prob_class_1 = np.array(all_prob_class_1)

    all_predictions = (all_prob_class_1 >= target_threshold).astype(int)
    all_confidences = [all_prob_class_1[idx] if p == 1 else (1.0 - all_prob_class_1[idx]) for idx, p in enumerate(all_predictions)]

    # Segunda passagem: Salvando os PNGs anotados em CPU via PIL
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

    # Métricas finais para as tabelas comparativas
    accuracy = accuracy_score(all_targets, all_predictions)
    f1_macro = f1_score(all_targets, all_predictions, average='macro', zero_division=0)
    prec_per_class = precision_score(all_targets, all_predictions, average=None, zero_division=0)
    rec_per_class = recall_score(all_targets, all_predictions, average=None, zero_division=0)
    cm = confusion_matrix(all_targets, all_predictions)

    metrics_json_dict = {
        "strategy_name": str(strategy_name),
        "total_test_samples": int(len(all_targets)),
        "optimal_threshold": float(target_threshold),
        "f1_macro_optimized": float(f1_macro),
        "accuracy_optimized": float(accuracy),
        "precision_class_0": float(prec_per_class[0]),
        "precision_class_1": float(prec_per_class[1]),
        "recall_class_0": float(rec_per_class[0]),
        "recall_class_1": float(rec_per_class[1])
    }
    with open(os.path.join(run_path, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_json_dict, f, indent=4)

    with open(os.path.join(run_path, "metricas_teste.txt"), "w", encoding="utf-8") as f:
        f.write(f"==================================================\n")
        f.write(f"    MÉTRICAS DE TESTE - ESTRATÉGIA: {strategy_name}\n")
        f.write(f"==================================================\n\n")
        f.write(f"Limiar de corte aplicado: {target_threshold:.4f}\n")
        f.write(f"F1-Macro Alcançado:       {f1_macro:.4f}\n")
        f.write(f"Acurácia Global:          {accuracy*100:.2f}%\n\n")
        f.write(f"Precision Classe 0:       {prec_per_class[0]:.4f} | Classe 1: {prec_per_class[1]:.4f}\n")
        f.write(f"Recall    Classe 0:       {rec_per_class[0]:.4f} | Classe 1: {rec_per_class[1]:.4f}\n")

    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Pred 0", "Pred 1"], yticklabels=["Real 0", "Real 1"], cbar=False, annot_kws={"size": 14, "weight": "bold"}, ax=ax_cm)
    ax_cm.set_title(f"Matriz de Confusão - {strategy_name}\n(Threshold: {target_threshold:.2f})", fontsize=10, pad=15, weight='bold')
    ax_cm.set_xlabel('Predito (Predicted)', fontsize=11)
    ax_cm.set_ylabel('Verdadeiro (Ground Truth)', fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(run_path, "matriz_confusao_teste.png"), dpi=300, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    RUN_PATH = "runs/run_20260615_103931_yolo26x_freeze0_res224_lr0.0005_AdamW_ep200_pat40"
    run_evaluation(run_path=RUN_PATH, dataset_test_path="../../dataset_yolo_res224/test", target_threshold=0.5, strategy_name="Standalone_Manual")