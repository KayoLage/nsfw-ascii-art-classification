# custom_trainer.py

import torch
import torch.nn as nn
from dataclasses import dataclass, field
from transformers import Trainer, TrainingArguments
from utils import FocalLoss, calculate_dataset_class_weights

@dataclass
class CustomTrainingArguments(TrainingArguments):
    """
    Estende os argumentos do Hugging Face para incluir os hiperparâmetros
    customizados que o Optuna irá otimizar dinamicamente.
    """
    loss_type: str = field(default="ce", metadata={"help": "Tipo de loss: focal, ce"})
    alpha_focal: float = field(default=0.80, metadata={"help": "Alpha para Focal Loss"})
    gamma_focal: float = field(default=2.0, metadata={"help": "Gamma para Focal Loss"})
    label_smoothing: float = field(default=0.0, metadata={"help": "Label smoothing para CrossEntropy"})
    unfreeze_blocks: int = field(default=2, metadata={"help": "Numero de blocos abertos no backbone do ViT"})


class CustomLossTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Calcula os pesos de forma centralizada uma única vez no init
        try:
            pesos = calculate_dataset_class_weights("../../dataset_yolo_res224")
        except Exception as e:
            print(f"⚠️ [ViT INIT] Nao foi possivel calcular pesos automaticamente ({e}). Usando fallback estático.")
            pesos = [1.0, 2.5]
            
        self.class_weights = torch.tensor(pesos, dtype=torch.float32)
        if torch.cuda.is_available():
            self.class_weights = self.class_weights.cuda()

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        
        loss_type = self.args.loss_type
        alpha_focal = self.args.alpha_focal
        gamma_focal = self.args.gamma_focal
        label_smoothing = self.args.label_smoothing
        
        # Seleção binária de loss: ou vai de Focal ou vai de CE Ponderada de forma simétrica ao YOLO
        if loss_type == "focal":
            loss_fct = FocalLoss(alpha=alpha_focal, gamma=gamma_focal, label_smoothing=label_smoothing)
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
            
        else:
            # Padrão "ce" aplicando os mesmos pesos dinâmicos do utils
            device = logits.device
            loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(device), label_smoothing=label_smoothing)
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
            
        return (loss, outputs) if return_outputs else loss

    def create_optimizer(self):
        """
        Sobrescreve a criação do otimizador para aplicar Taxas de Aprendizado Diferenciais.
        O backbone recebe 10x menos LR que a cabeça linear para evitar overfitting destrutivo.
        """
        if self.optimizer is None:
            base_lr = self.args.learning_rate
            backbone_lr = base_lr * 0.1
            
            classifier_params = []
            backbone_params = []
            
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                if "classifier" in name:
                    classifier_params.append(param)
                else:
                    backbone_params.append(param)
            
            optimizer_grouped_parameters = []
            if classifier_params:
                optimizer_grouped_parameters.append({"params": classifier_params, "lr": base_lr})
            if backbone_params:
                optimizer_grouped_parameters.append({
                    "params": backbone_params, 
                    "lr": backbone_lr, 
                    "weight_decay": self.args.weight_decay
                })
            
            if not optimizer_grouped_parameters:
                return super().create_optimizer()
                
            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args)
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
            
            print(f"⚖️ [Layer-wise LR] Otimizador Iniciado -> Classifier LR: {base_lr:.2e} | Backbone LR: {backbone_lr:.2e}")
            
        return self.optimizer