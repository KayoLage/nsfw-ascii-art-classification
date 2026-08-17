# ResNet/test.py

import os
import sys
import json
import torch
import random
import numpy as np
import pandas as pd
import torchvision.models as models
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.amp import autocast
from sklearn.metrics import confusion_matrix

# 1. Garante que o Python encontre o data_augs e set_global_seed na raiz (2 níveis acima)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

# 2. Garante que encontre scripts na pasta pai (1 nível acima, se necessário)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# 3. Garante o escopo da pasta local do ResNet
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from data_loader import ASCIIDataLoader
from utils import compute_core_metrics, plot_standard_confusion_matrix
from set_global_seed import set_global_seed


# =========================================================================
# 📊 AVALIAÇÃO CEGA NO TESTE (LIMIAR FIXO 0.5)
# =========================================================================
def run_evaluation(run_path, dataset_path, model_name, loss_type, res=224, target_threshold=0.5):
    
    set_global_seed()
    
    caminho_fonte = "../../lmroman10-regular.otf"
    if os.path.exists(caminho_fonte):
        from matplotlib import font_manager
        font_manager.fontManager.addfont(caminho_fonte)
        prop = font_manager.FontProperties(fname=caminho_fonte)
        plt.rcParams['font.family'] = prop.get_name()
        print(f"🎨 [FONTE] Fonte customizada aplicada com sucesso à Matriz de Confusão: {prop.get_name()}")
    else:
        print("⚠️ [FONTE] Arquivo de fonte não localizado. Usando fontes padrão do sistema.")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = os.path.join(run_path, f"best_model_{model_name}.pth")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Erro: checkpoint {checkpoint_path} não localizado.")

    print(f"\n--- Executando Avaliação Definitiva no Conjunto de TESTE ({model_name.upper()}) ---")
    print(f"Aplicando Limiar Fixo: {target_threshold:.4f}")
    print(f"Buscando imagens em: {dataset_path}")

    factory = ASCIIDataLoader(
        data_dir=dataset_path, batch_size=32, num_workers=2, 
        scale=0.0, p_erase=0.0, hflip_p=0.0, vflip_p=0.0, 
        res=res
    )
    
    # Resgata as classes de treino para manter a simetria exata do mapeamento de IDs
    _, train_classes = factory.get_loader('train')
    test_loader, _ = factory.get_loader('test')
    num_classes = len(train_classes)

    # Reconstrói o esqueleto estrutural do modelo original
    model = models.get_model(model_name, weights=None)
    
    if hasattr(model, "fc"):
        # ResNet
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)
    elif hasattr(model, "classifier"):
        # MobileNetV3 / EfficientNet
        num_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(num_features, num_classes)
    else:
        raise NotImplementedError(f"A topologia de classificação do modelo '{model_name}' não é suportada automaticamente.")
    
    # Acopla a carga de pesos recordistas salvos pelo early-stopping
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()

    orig_num_workers = test_loader.num_workers
    test_loader.num_workers = 0

    all_targets, all_images, all_prob_class_1, all_original_filenames = [], [], [], []
    preds_dir = os.path.join(run_path, "preds_test")
    os.makedirs(preds_dir, exist_ok=True)

    if hasattr(test_loader, 'batch_sampler') and hasattr(test_loader.batch_sampler, '__iter__'):
        try:
            indices_sequenciais_sampler = [idx for lote in list(test_loader.batch_sampler) for idx in lote]
        except TypeError:
            indices_sequenciais_sampler = list(range(len(test_loader.dataset)))
    else:
        indices_sequenciais_sampler = list(range(len(test_loader.dataset)))

    idx_global = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            with autocast(device_type='cuda', dtype=torch.bfloat16):
                outputs = model(images)
                probabilities = torch.softmax(outputs, dim=1)

            for i in range(images.size(0)):
                all_targets.append(labels[i].item())
                all_prob_class_1.append(probabilities[i, 1].item())
                all_images.append(images[i].cpu())

                if idx_global < len(indices_sequenciais_sampler):
                    idx_dataset = indices_sequenciais_sampler[idx_global]
                    caminho_completo_disco = test_loader.dataset.base_dataset.samples[idx_dataset][0] 
                    all_original_filenames.append(os.path.basename(caminho_completo_disco))
                else:
                    all_original_filenames.append(f"img_unknown_{idx_global}.png")
                idx_global += 1

    test_loader.num_workers = orig_num_workers
    all_targets = np.array(all_targets)
    all_prob_class_1 = np.array(all_prob_class_1)
    all_predictions = (all_prob_class_1 >= target_threshold).astype(int)
    all_confidences = [all_prob_class_1[idx] if p == 1 else (1.0 - all_prob_class_1[idx]) for idx, p in enumerate(all_predictions)]

    # Tensores para desfazer a normalização padrão do ImageNet
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    all_plot_filenames = []
    for idx in tqdm(range(len(all_images)), desc="Salvando Imagens Anotadas"):
        t_idx, p_idx, c_val = all_targets[idx], all_predictions[idx], all_confidences[idx]
        nome_real_original = all_original_filenames[idx]
        nome_puro = os.path.splitext(nome_real_original)[0]
        
        filename_plot = f"{nome_puro}_pred{p_idx}_gt{t_idx}.png"
        all_plot_filenames.append(filename_plot)
        
        # Desnormalização matemática antes de converter para o matplotlib
        img_desnormalizada = (all_images[idx] * std) + mean
        np_img = img_desnormalizada.permute(1, 2, 0).numpy()
        np_img = np.clip(np_img, 0, 1)
        
        fig, ax = plt.subplots(figsize=(5, 5), facecolor='black')
        ax.imshow(np_img)
        ax.axis('off')
        
        text_color = "green" if p_idx == t_idx else "red"
        title_text = f"Arquivo: {nome_real_original}\nTrue: {train_classes[t_idx]} | Pred: {train_classes[p_idx]} ({c_val * 100:.1f}%)"
        ax.set_title(title_text, color=text_color, fontsize=10, weight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(preds_dir, filename_plot), facecolor=fig.get_facecolor(), edgecolor='none', dpi=120)
        plt.close(fig)

    test_res = compute_core_metrics(y_true=all_targets, y_pred=all_predictions, y_score=all_prob_class_1)

    metrics_json_dict = {
        "model_architecture": str(model_name),
        "f1_class_0": test_res["sfw_f1"],
        "f1_class_1": test_res["nsfw_f1"],
        "f1_macro": test_res["f1_macro"],
        "accuracy": test_res["accuracy"],
        "precision_class_0": test_res["sfw_precision"],
        "precision_class_1": test_res["nsfw_precision"],
        "recall_class_0": test_res["sfw_recall"],
        "recall_class_1": test_res["nsfw_recall"],
        "roc_auc": test_res["roc_auc"]
    }
    with open(os.path.join(run_path, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_json_dict, f, indent=4, ensure_ascii=False)

    cm = confusion_matrix(all_targets, all_predictions)
    plot_standard_confusion_matrix(
        cm=cm,
        class_names=["SFW", "NSFW"],
        output_path=os.path.join(run_path, "matriz_confusao_teste.png")
    )

    pd.DataFrame({
        'nome_original_disco': all_original_filenames,
        'plot_gerado_preds': all_plot_filenames,
        'classe_real_id': all_targets,
        'classe_real_nome': [train_classes[t] for t in all_targets],
        'predicao_id': all_predictions,
        'predicao_nome': [train_classes[p] for p in all_predictions],
        'confianca_decidida': all_confidences,
        'probabilidade_crua_classe_1': all_prob_class_1
    }).to_csv(os.path.join(preds_dir, "test_predictions.csv"), index=False)

    print("\n" + "=" * 70)
    print(f"📊 MÉTRICAS FINAIS NO CONJUNTO DE TESTE ({model_name.upper()}):")
    print(f"   F1-Macro:                {metrics_json_dict['f1_macro']:.4f}")
    print(f"   Accuracy:                {metrics_json_dict['accuracy']:.4f}")
    print(f"   F1 Classe 0:             {metrics_json_dict['f1_class_0']:.4f}")
    print(f"   F1 Classe 1:             {metrics_json_dict['f1_class_1']:.4f}")
    print(f"   Recall Classe 1:         {metrics_json_dict['recall_class_1']:.4f}")
    print(f"   ROC-AUC:                 {metrics_json_dict['roc_auc']:.4f}")
    print("=" * 70)

    del model
    torch.cuda.empty_cache()
    return test_res["f1_macro"]


if __name__ == "__main__":
    RUN_PATH = "runs/resnet50/run_20260628_164112_unfreeze-1_bs16_lr0.0003_loss_ce"
    DATASET_PATH = "../../data/dataset_res224"
    
    MODEL_NAME = "resnet50"
    IMG_RES = 224
    LOSS_TYPE = "ce"

    f1_final = run_evaluation(
        run_path=RUN_PATH,
        dataset_path=DATASET_PATH,
        model_name=MODEL_NAME,
        loss_type=LOSS_TYPE,
        res=IMG_RES,
        target_threshold=0.5
    )