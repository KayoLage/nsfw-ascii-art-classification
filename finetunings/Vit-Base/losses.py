# losses.py
import torch
import torch.nn as nn
from transformers import Trainer

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # Probabilidade da classe correta
        
        # ⚖️ Aplica o Alpha dinamicamente: self.alpha para a classe 1 (rara) 
        # e (1 - self.alpha) para a classe 0 (majoritária)
        alpha_weight = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        
        focal_loss = alpha_weight * ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

class CustomLossTrainer(Trainer):
    def __init__(self, *args, loss_type="ce", alpha_focal=0.25, gamma_focal=2.0, label_smoothing=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_type = loss_type
        self.alpha_focal = alpha_focal
        self.gamma_focal = gamma_focal
        self.label_smoothing = label_smoothing

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        
        # Seleção dinâmica da Loss
        if self.loss_type == "focal":
            loss_fct = FocalLoss(alpha=self.alpha_focal, gamma=self.gamma_focal)
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
            
        elif self.loss_type == "weighted_ce":
            # Exemplo de pesos: 1.0 para classe 0 (SFW) e 2.5 para classe 1 (NSFW)
            device = logits.device
            pesos_classes = torch.tensor([1.0, 2.5], device=device)
            loss_fct = nn.CrossEntropyLoss(weight=pesos_classes)
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
            
        else:  # Padrão "ce" (CrossEntropy com label smoothing)
            loss_fct = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
            
        return (loss, outputs) if return_outputs else loss