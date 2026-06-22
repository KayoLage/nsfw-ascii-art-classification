# utils.py
import os
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support

# ==============================================================================
# 1. MOTOR DE LOSS UNIVERSAL (PYTORCH PURO)
# ==============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.80, gamma=2.0, reduction='mean', label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        # inputs: logits do modelo [Batch, Num_Classes]
        # targets: ids das classes reais [Batch]
        ce_loss = F.cross_entropy(
            inputs, targets, reduction='none', label_smoothing=self.label_smoothing
        )
        pt = torch.exp(-ce_loss)
        
        # Balanço dinâmico: alpha para classe 1 (NSFW), 1-alpha para classe 0 (SFW)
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
def compute_core_metrics(y_true, y_pred):
    """
    Calcula as métricas de classificação de forma idêntica para qualquer modelo.
    y_true: Array contendo os IDs reais das classes.
    y_pred: Array contendo as predições decididas pelo modelo.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Macro métricas gerais
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    accuracy = np.mean(y_pred == y_true)
    
    # Métricas específicas por classe (0 = SFW, 1 = NSFW)
    prec_per_class, rec_per_class, f1_per_class, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1], zero_division=0
    )
    
    # Dicionário padronizado com nomenclatura fixa para gráficos e JSONs
    return {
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
    }

def calculate_dataset_class_weights(data_dir):
    """
    Varre a pasta train/ do dataset, conta as imagens por classe e devolve
    os pesos balanceados por raiz quadrada de forma universal.
    """
    train_dir = os.path.join(data_dir, "train")
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"❌ Diretório de treino não encontrado em: {train_dir}")
        
    classes = sorted([c for c in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, c))])
    
    # Contagem robusta ignorando arquivos ocultos (.ipynb_checkpoints, .DS_Store, etc)
    contagem_por_classe = [
        len([f for f in os.listdir(os.path.join(train_dir, c)) 
             if os.path.isfile(os.path.join(train_dir, c, f)) and not f.startswith('.')]) 
        for c in classes
    ]
    
    total_imagens = sum(contagem_por_classe)
    
    # Lógica de balanceamento por raiz quadrada (idêntica ao que o seu YOLO usava)
    pesos_suaves = np.sqrt(total_imagens / np.array(contagem_por_classe, dtype=np.float32))
    pesos_normalizados = (pesos_suaves / np.mean(pesos_suaves)).tolist()
    
    print(f"⚖️  [UTILS] Pesos calculados dinamicamente para {classes}: {pesos_normalizados}")
    return pesos_normalizados