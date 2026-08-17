# finetunings/utils.py

import os
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score 

# ==============================================================================
# 1. MOTOR DE LOSS UNIVERSAL (PYTORCH PURO)
# ==============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.80, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: logits do modelo [Batch, Num_Classes]
        # targets: ids das classes reais [Batch]
        
        # 🟢 Removido o parâmetro label_smoothing daqui
        ce_loss = F.cross_entropy(
            inputs, targets, reduction='none'
        )
        pt = torch.exp(-ce_loss)
        
        # Balanço dinâmico: alpha para classe 1 (Café/NSFW), 1-alpha para classe 0 (SFW)
        # Fórmula: alpha * (1 - pt)**gamma * ce_loss
        alpha_weight = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        focal_loss = alpha_weight * ((1.0 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# ==============================================================================
# 2. MOTOR DE MÉTRICAS UNIVERSAL (NUMPY / SKLEARN PURO)
# ==============================================================================
def compute_core_metrics(y_true, y_pred, y_score=None):
    """
    Calcula as métricas de classificação de forma idêntica para qualquer modelo.
    y_true: Array contendo os IDs reais das classes.
    y_pred: Array contendo as predições decididas pelo modelo (0 ou 1).
    y_score: Array opcional com as probabilidades contínuas pós-Softmax da inferência.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Macro métricas gerais
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    accuracy = np.mean(y_pred == y_true)
    
    # Métricas específicas por classe (0 = SFW, 1 = Café/NSFW)
    prec_per_class, rec_per_class, f1_per_class, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1], zero_division=0
    )
    
    # Dicionário padronizado com nomenclatura fixa para gráficos e JSONs
    metrics = {
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "sfw_f1": float(f1_per_class[0]),
        "sfw_precision": float(prec_per_class[0]),
        "sfw_recall": float(rec_per_class[0]),
        "nsfw_f1": float(f1_per_class[1]),
        "nsfw_precision": float(prec_per_class[1]),
        "nsfw_recall": float(rec_per_class[1]),
        "roc_auc": None # Fallback caso não seja possível calcular
    }
    
    # 🚀 Cálculo seguro e dinâmico de ROC AUC
    if y_score is not None:
        try:
            y_score = np.array(y_score)
            if len(y_score.shape) > 1 and y_score.shape[1] == 2:
                y_score_pos = y_score[:, 1]
            else:
                y_score_pos = y_score
                
            if len(np.unique(y_true)) > 1:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_score_pos))
        except Exception as e:
            print(f"⚠️ Erro ao calcular ROC AUC no motor de métricas: {e}")
            
    return metrics


# ==============================================================================
# 3. BALANCEADOR DINÂMICO DE DATASET
# ==============================================================================
def calculate_dataset_class_weights(data_dir):
    """
    Varre a pasta train/ do dataset, conta as imagens por classe e devolve
    os pesos balanceados por raiz quadrada de forma universal.
    """
    train_dir = os.path.join(data_dir, "train")
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"❌ Diretório de treino não encontrado em: {train_dir}")
        
    classes = sorted([c for c in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, c))])
    
    contagem_por_classe = [
        len([f for f in os.listdir(os.path.join(train_dir, c)) 
             if os.path.isfile(os.path.join(train_dir, c, f)) and not f.startswith('.')]) 
        for c in classes
    ]
    
    total_imagens = sum(contagem_por_classe)
    
    pesos_suaves = np.sqrt(total_imagens / np.array(contagem_por_classe, dtype=np.float32))
    pesos_normalizados = (pesos_suaves / np.mean(pesos_suaves)).tolist()
    
    print(f"[UTILS] Pesos calculados dinamicamente para {classes}: {pesos_normalizados}")
    return pesos_normalizados


# ==============================================================================
# 4. AGREGADOR DE MÉTRICAS PARA VALIDAÇÃO CRUZADA (K-FOLD)
# ==============================================================================
CV_METRIC_KEYS = [
    "f1_class_0", "f1_class_1", "f1_macro", "accuracy",
    "precision_class_0", "precision_class_1",
    "recall_class_0", "recall_class_1", "roc_auc",
]

def aggregate_cv_metrics(fold_metrics_list):
    """
    Recebe uma lista de dicts no schema salvo por cada test.py (um test_metrics.json
    por fold) e devolve média + desvio padrão amostral (ddof=1) por métrica, junto
    com os valores brutos de cada fold para auditoria.
    """
    summary = {"n_folds": len(fold_metrics_list), "folds": fold_metrics_list}
    for key in CV_METRIC_KEYS:
        valores = [m[key] for m in fold_metrics_list if m.get(key) is not None]
        if not valores:
            summary[f"{key}_mean"] = None
            summary[f"{key}_std"] = None
            continue
        arr = np.array(valores, dtype=np.float64)
        summary[f"{key}_mean"] = float(arr.mean())
        summary[f"{key}_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return summary


# ==============================================================================
# 5. PLOT MATRIZ CONFUSAO
# ==============================================================================
def plot_standard_confusion_matrix(cm, class_names, output_path):
    """
    Gera uma matriz de confusão minimalista e padronizada para as publicações.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    fig, ax = plt.subplots(figsize=(5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
        ax=ax
    )
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)