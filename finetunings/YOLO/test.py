# YOLO/test.py
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import json
import torch
import random
import numpy as np
from tqdm import tqdm
from pathlib import Path

from ultralytics import YOLO
from utils import compute_core_metrics, plot_standard_confusion_matrix
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import confusion_matrix

from set_global_seed import set_global_seed

# Adicione este import no topo do arquivo junto com os outros
import matplotlib.pyplot as plt

def modelo_nome_do_run(run_path):
    """
    Nome canônico do modelo desta run. A fonte é o campo "modelo" gravado por
    train.py em train_hyperparameters.json; o nome da pasta do modelo
    (runs/<modelo>/<grupo>/<run>/) serve de plano B.
    """
    hp = os.path.join(run_path, "train_hyperparameters.json")
    if os.path.exists(hp):
        try:
            with open(hp, "r", encoding="utf-8") as f:
                nome = json.load(f).get("modelo")
            if nome:
                return str(nome)
        except (json.JSONDecodeError, OSError):
            pass

    partes = os.path.abspath(run_path).split(os.sep)
    if "runs" in partes:
        i = partes.index("runs")
        if i + 1 < len(partes):
            return partes[i + 1]
    return "yolo"


def run_evaluation(run_path, dataset_test_path, target_threshold=0.5, imgsz=224):

    set_global_seed()
    
    caminho_fonte = "../../lmroman10-regular.otf" 
    if os.path.exists(caminho_fonte):
        from matplotlib import font_manager
        # Registra a fonte no gerenciador do Matplotlib
        font_manager.fontManager.addfont(caminho_fonte)
        prop = font_manager.FontProperties(fname=caminho_fonte)
        # Força o Matplotlib a usar a fonte registrada por padrão
        plt.rcParams['font.family'] = prop.get_name()
        print(f"🎨 [FONTE] Fonte customizada aplicada com sucesso à Matriz de Confusão: {prop.get_name()}")
    else:
        print("⚠️ [FONTE] Arquivo de fonte não localizado para o Matplotlib. Usando fonte padrão.")

    model_path = os.path.join(run_path, "weights", "best_f1.pt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Erro: Nenhum arquivo de pesos válido encontrado em '{run_path}/weights/'")

    print(f"\n--- Executando Avaliação Definitiva no Conjunto de TESTE (F1-Macro Otimizado) ---")
    print(f"Aplicando Limiar Fixo: {target_threshold:.4f}")
    print(f"Buscando imagens em: {dataset_test_path}")

    extensoes_suportadas = {'.webp', '.tif', '.bmp', '.heif', '.dng', '.mpo', '.jpg', '.jpeg', '.png', '.jpeg2000', '.heic', '.jp2', '.avif', '.tiff'}
    
    lista_imagens = [
        str(p) for p in Path(dataset_test_path).rglob('*') 
        if p.suffix.lower() in extensoes_suportadas
    ]

    if len(lista_imagens) == 0:
        raise ValueError(f"Erro Crítico: Nenhuma imagem válida encontrada nas subpastas de: {dataset_test_path}")

    print(f"➔ Total de imagens localizadas para o teste: {len(lista_imagens)}")

    subpastas = sorted([d.name for d in Path(dataset_test_path).iterdir() if d.is_dir() and not d.name.startswith('.')])
    
    class_to_idx = {}
    for idx, nome_pasta in enumerate(subpastas):
        try:
            class_to_idx[nome_pasta] = int(nome_pasta)
        except ValueError:
            class_to_idx[nome_pasta] = idx
            
    print(f"➔ Mapeamento de classes estruturado: {class_to_idx}")

    model = YOLO(model_path)

    results = model.predict(
        source=lista_imagens,
        imgsz=imgsz,
        conf=0.0,
        device=0,
        stream=True,
        verbose=False,
        batch=8,
        half=True,
    )


    preds_test_dir = os.path.join(run_path, "preds_test")
    for c in ["0", "1"]:
        os.makedirs(os.path.join(preds_test_dir, c), exist_ok=True)

    all_targets = []
    all_prob_class_1 = []
    amostras_info = []

    for idx, r in enumerate(results):
        caminho_img = Path(lista_imagens[idx])
        classe_real_str = caminho_img.parent.name
        
        if classe_real_str in class_to_idx:
            tc = class_to_idx[classe_real_str]
        else:
            try:
                tc = int(classe_real_str)
            except ValueError:
                print(f"⚠️ Ignorando arquivo fora do padrão de subpastas: {caminho_img.name}")
                continue

        p1 = float(r.probs.data[1].item())
        all_targets.append(tc)
        all_prob_class_1.append(p1)
        amostras_info.append((str(caminho_img), tc, p1))

    if len(all_targets) == 0:
        raise ValueError(f"Erro Crítico: Nenhuma imagem pôde ter suas métricas computadas.")

    del model
    torch.cuda.empty_cache()

    all_targets = np.array(all_targets)
    all_prob_class_1 = np.array(all_prob_class_1)

    all_predictions = (all_prob_class_1 >= target_threshold).astype(int)
    all_confidences = [all_prob_class_1[idx] if p == 1 else (1.0 - all_prob_class_1[idx]) for idx, p in enumerate(all_predictions)]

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
        padded_bbox = (bbox[0] - 2, bbox[1] - 2, padded_bbox_width := bbox[2] + 2, bbox[3] + 2) # small format fix inline
        draw.rectangle((bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2), fill="black")
        draw.text((6, 6), texto_confianca, font=font, fill="yellow")

        novo_nome_arquivo = f"{caminho_img.stem}_pred{pred_class}_gt{true_class}.png"
        img.save(os.path.join(preds_test_dir, str(pred_class), novo_nome_arquivo))

    res_metrics = compute_core_metrics(y_true=all_targets, y_pred=all_predictions, y_score=all_prob_class_1)
    cm = confusion_matrix(all_targets, all_predictions)
    
    metrics_json_dict = {
        # Nome canônico do modelo: é por ele que test_kfold.py agrupa os folds e
        # nomeia reports/test_metrics_<modelo>_cv.json. Sem este campo, o
        # agrupamento cairia no nome da pasta e poderia divergir do arquivo que
        # main.py grava, fazendo o mesmo modelo aparecer duas vezes na análise.
        "model_architecture": modelo_nome_do_run(run_path),
        "f1_class_0": res_metrics["sfw_f1"],
        "f1_class_1": res_metrics["nsfw_f1"],
        "f1_macro": res_metrics["f1_macro"],
        "accuracy": res_metrics["accuracy"],
        "precision_class_0": res_metrics["sfw_precision"],
        "precision_class_1": res_metrics["nsfw_precision"],
        "recall_class_0": res_metrics["sfw_recall"],
        "recall_class_1": res_metrics["nsfw_recall"],
        "roc_auc": res_metrics["roc_auc"]
    }

    with open(os.path.join(run_path, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_json_dict, f, indent=4)

    print("\n" + "=" * 70)
    print("📊 MÉTRICAS FINAIS NO CONJUNTO DE TESTE:")
    print(f"   F1-Macro:                {metrics_json_dict['f1_macro']:.4f}")
    print(f"   Accuracy:                {metrics_json_dict['accuracy']:.4f}")
    print(f"   F1 Classe 0:             {metrics_json_dict['f1_class_0']:.4f}")
    print(f"   F1 Classe 1:             {metrics_json_dict['f1_class_1']:.4f}")
    print(f"   Recall Classe 1:         {metrics_json_dict['recall_class_1']:.4f}")
    print(f"   ROC-AUC:                 {metrics_json_dict['roc_auc']:.4f}")
    print("=" * 70)

    plot_standard_confusion_matrix(
        cm=cm,
        class_names=["SFW", "NSFW"],
        output_path=os.path.join(run_path, "matriz_confusao_teste.png")
    )

if __name__ == "__main__":
    RUN_PATH = "runs/run_20260628_202558_yolo26x_freezeNone_res224_loss_ce"
    DATASET_TESTE = "../../data/dataset_res224/test"
    
    run_evaluation(
        run_path=RUN_PATH, 
        dataset_test_path=DATASET_TESTE, 
        target_threshold=0.5,
        imgsz=224
    )