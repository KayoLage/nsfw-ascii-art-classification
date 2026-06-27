# custom_yolo.py

import os
import copy
import torch
import numpy as np
import torch.nn.functional as F

from ultralytics.utils import LOGGER
from ultralytics.models.yolo.classify import ClassificationTrainer, ClassificationValidator
from utils import compute_core_metrics, FocalLoss, calculate_dataset_class_weights

# ==============================================================================
# 1. VALIDADOR CUSTOMIZADO
# ==============================================================================
class CustomClassificationValidator(ClassificationValidator):

    def __call__(self, trainer=None, model=None):
        if trainer is not None:
            self.trainer = trainer
        return super().__call__(trainer=trainer, model=model)

    def init_metrics(self, model):
        super().init_metrics(model)
        self.all_true = []
        self.all_pred = []
        self.epoch_loss_values = []
        if not hasattr(self, "best_f1_score"):
            self.best_f1_score = 0.0

    def preprocess(self, batch):
        if getattr(self, "seen", 0) == 0:
            self.all_true = []
            self.all_pred = []
            self.epoch_loss_values = []
        return super().preprocess(batch)

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)

        if self.trainer is not None:
            with torch.no_grad():
                # 🟢 self.trainer.criterion agora usa a MESMA assinatura que o
                # model.criterion usa internamente: (preds, batch_dict) -> (loss, loss_detach)
                current_loss, _ = self.trainer.criterion(preds, batch)
                self.epoch_loss_values.append(current_loss.item())

        targets_np = batch["cls"].cpu().view(-1).numpy()
        logits_capsula = preds[1] if isinstance(preds, (list, tuple)) else preds
        predictions = logits_capsula.argmax(dim=1).cpu().numpy() if isinstance(logits_capsula, torch.Tensor) else [int(p.probs.top1) for p in preds]

        self.all_true.extend(targets_np)
        self.all_pred.extend(predictions)

    def get_stats(self):
        y_true = np.array(self.all_true)
        y_pred = np.array(self.all_pred)

        res = compute_core_metrics(y_true=y_true, y_pred=y_pred)
        f1_macro = res["f1_macro"]
        recall_c1 = res["nsfw_recall"]
        precision_c1 = res.get("nsfw_precision", 0.0) 
        mean_val_loss = np.mean(self.epoch_loss_values) if self.epoch_loss_values else 0.0

        self.loss_items = torch.tensor([mean_val_loss], device=self.device)

        LOGGER.info(
            f"\n[MÉTRICAS DE VALIDAÇÃO]\n"
            f" -> F1-Macro:    {f1_macro:.4f}\n"
            f" -> Recall NFSW: {recall_c1:.4f}\n"
            f" -> Val Loss:    {mean_val_loss:.4f}\n"
        )

        if self.trainer is not None and f1_macro > self.best_f1_score:
            self.best_f1_score = f1_macro
            pasta_pesos = os.path.join(self.save_dir, "weights")
            os.makedirs(pasta_pesos, exist_ok=True)

            raw_model = self.trainer.model
            model_to_save = raw_model.module if hasattr(raw_model, "module") else raw_model
            torch.save({"model": copy.deepcopy(model_to_save), "train_args": vars(self.trainer.args)}, os.path.join(pasta_pesos, "best_f1.pt"))

        stats = super().get_stats()
        stats["fitness"] = f1_macro
        stats["metrics/f1_macro"] = f1_macro
        stats["metrics/f1_c1"] = res["nsfw_f1"]
        stats["metrics/recall_c1"] = recall_c1
        stats["metrics/precision_c1"] = precision_c1 
        return stats


# ==============================================================================
# 2. MOTOR MATEMÁTICO DA LOSS CUSTOMIZADA
# ==============================================================================
class CustomYoloLoss(torch.nn.Module):
    """
    Este objeto NÃO guarda mais referência ao trainer.

    Motivo: este criterion vai morar dentro de `model.criterion` (não mais
    apenas em `trainer.criterion`). O Ultralytics cria o EMA fazendo
    `deepcopy(model)` logo após `setup_model()`. Se este objeto guardasse
    `self.trainer`, o deepcopy tentaria clonar o trainer inteiro junto
    (dataloader, optimizer, scaler...), o que é lento, pesado e arriscado.

    Por isso ele só guarda valores simples (floats/strings) e um buffer de
    tensor — copiáveis e serializáveis sem problema.
    """
    def __init__(self, loss_type="ce", alpha_focal=0.25, gamma_focal=2.0,
                 label_smoothing=0.0, class_weights=None):
        super().__init__()
        self.loss_type = loss_type
        self.alpha_focal = alpha_focal
        self.gamma_focal = gamma_focal
        self.label_smoothing = label_smoothing

        cw = class_weights if class_weights is not None else torch.empty(0)
        # persistent=False -> não entra no state_dict do checkpoint
        self.register_buffer("class_weights", cw, persistent=False)

    def _raw(self, logits, targets):
        """Cálculo puro da loss, dado os logits e os targets já extraídos."""
        if self.loss_type == "focal":
            focal_fn = FocalLoss(alpha=self.alpha_focal, gamma=self.gamma_focal,
                                  label_smoothing=self.label_smoothing)
            return focal_fn(logits, targets)
        elif self.loss_type == "weighted_ce":
            return F.cross_entropy(logits, targets, weight=self.class_weights.to(logits.dtype),
                                    label_smoothing=self.label_smoothing)
        else:
            return F.cross_entropy(logits, targets, weight=None,
                                    label_smoothing=self.label_smoothing)

    def forward(self, preds, batch):
        """
        Assinatura EXIGIDA pelo Ultralytics: `BaseModel.loss()` chama
        `self.criterion(preds, batch)` e espera de volta uma tupla
        `(loss_para_backward, loss_items_para_log)`.

        `batch` aqui é o dict completo do batch (com a chave "cls"), não
        apenas o tensor de targets — diferente da versão anterior desta
        classe, que recebia `targets` direto.
        """
        logits = preds[1] if isinstance(preds, (list, tuple)) else preds
        targets = (batch["cls"] if isinstance(batch, dict) else batch).to(logits.device)
        loss = self._raw(logits, targets)
        return loss, loss.detach()


# ==============================================================================
# 3. TRAINER CUSTOMIZADO
# ==============================================================================
class WeightedClassificationTrainer(ClassificationTrainer):
    # Valores de fallback caso seja instanciado sem variáveis de ambiente
    loss_type = "ce"
    alpha_focal = 0.25
    gamma_focal = 2.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.loss_type = os.environ.get("YOLO_LOSS_TYPE", "ce")
        self.alpha_focal = float(os.environ.get("YOLO_ALPHA_FOCAL", "0.25"))
        self.gamma_focal = float(os.environ.get("YOLO_GAMMA_FOCAL", "2.0"))

        if self.loss_type in ["focal", "weighted_ce"]:
            pesos = calculate_dataset_class_weights(self.args.data)
            class_weights = torch.tensor(pesos, dtype=torch.float32)
        else:
            class_weights = None

        # Guardado no trainer só por conveniência (o validator chama via
        # self.trainer.criterion). A cópia que realmente importa para o
        # treino/backward é injetada em get_model(), dentro do model.
        self.criterion = CustomYoloLoss(
            loss_type=self.loss_type,
            alpha_focal=self.alpha_focal,
            gamma_focal=self.gamma_focal,
            label_smoothing=getattr(self.args, "label_smoothing", 0.0),
            class_weights=class_weights,
        )

        print("\n" + "=" * 70)
        if self.loss_type == "focal":
            print(f"📊 [YOLO LOSS] MODE: FOCAL LOSS | Alpha: {self.alpha_focal} | Gamma: {self.gamma_focal}")
        elif self.loss_type == "weighted_ce":
            print(f"📊 [YOLO LOSS] MODE: WEIGHTED CROSS-ENTROPY")
        else:
            print(f"📊 [YOLO LOSS] MODE: CROSS-ENTROPY PADRÃO")
        print("=" * 70)

    def get_model(self, cfg=None, weights=None, verbose=True):
        """
        A CORREÇÃO REAL DO BUG.

        O Ultralytics nunca chama `trainer.compute_loss()` — o loop de
        treino faz `self.model(batch)`, que internamente usa
        `model.criterion` (não `trainer.criterion`). Sem este override,
        `model.criterion` ficava sempre como `v8ClassificationLoss`
        (cross-entropy padrão do Ultralytics, fixo), e por isso a loss
        nunca mudava entre focal/weighted_ce/ce.

        Precisa injetar AQUI (dentro de get_model, chamado por
        setup_model()) e não em outro lugar, porque o EMA
        (`self.ema = ModelEMA(self.model)`) é criado por deepcopy do model
        pouco depois — se a injeção viesse depois disso, o EMA continuaria
        com o criterion padrão.
        """
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        model.criterion = self.criterion
        return model

    def build_dataset(self, img_path, mode="train", batch=None):
        from data_augs import AugmentedClassificationDataset
        return AugmentedClassificationDataset(
            root=img_path, 
            args=self.args, 
            augment=(mode == "train"), 
            prefix=mode
        )

    def get_validator(self):
        self.loss_names = ['loss']
        validator = CustomClassificationValidator(self.test_loader, save_dir=self.save_dir, args=copy.deepcopy(self.args))
        validator.trainer = self
        return validator

    def plot_results(self):
        import pandas as pd
        import matplotlib.pyplot as plt

        csv_file = os.path.join(self.save_dir, 'results.csv')
        if not os.path.exists(csv_file):
            LOGGER.warning(f"⚠️ results.csv não encontrado. Gráfico abortado.")
            return

        try:
            df = pd.read_csv(csv_file)
            df.columns = [c.strip() for c in df.columns]
            epochs = df['epoch'] if 'epoch' in df.columns else range(len(df))

            fig, ax = plt.subplots(1, 2, figsize=(15, 6))
            
            if 'train/loss' in df.columns:
                ax[0].plot(epochs, df['train/loss'], label='Train Loss', color='#1f77b4', linewidth=2, linestyle='--')
            if 'val/loss' in df.columns:
                ax[0].plot(epochs, df['val/loss'], label='Val Loss (Custom)', color='#d62728', linewidth=2)
            
            ax[0].set_title(f'Histórico de Loss ({self.loss_type.upper()})', fontsize=14, fontweight='bold')
            ax[0].set_xlabel('Época', fontsize=12)
            ax[0].set_ylabel('Loss', fontsize=12)
            ax[0].grid(True, linestyle=':', alpha=0.6)
            ax[0].legend(fontsize=11)

            if 'metrics/f1_macro' in df.columns:
                ax[1].plot(epochs, df['metrics/f1_macro'], label='F1-Macro (Fitness)', color='#9467bd', linewidth=2.5)
            if 'metrics/recall_c1' in df.columns:
                ax[1].plot(epochs, df['metrics/recall_c1'], label='Recall (Classe 1)', color='#ff7f0e', linewidth=2)
            if 'metrics/precision_c1' in df.columns:
                ax[1].plot(epochs, df['metrics/precision_c1'], label='Precision (Classe 1)', color='#2ca02c', linewidth=2)

            ax[1].set_title('Métricas de Validação SIBGRAPI', fontsize=14, fontweight='bold')
            ax[1].set_xlabel('Época', fontsize=12)
            ax[1].set_ylabel('Score', fontsize=12)
            ax[1].set_ylim(-0.05, 1.05)
            ax[1].grid(True, linestyle=':', alpha=0.6)
            ax[1].legend(fontsize=11, loc='lower right')

            plt.tight_layout()
            plot_path = os.path.join(self.save_dir, 'results.png')
            plt.savefig(plot_path, dpi=200)
            plt.close()
            LOGGER.info(f"📊 [CUSTOM GRAPH] results.png gerado com sucesso em: {plot_path}")
        except Exception as e:
            LOGGER.error(f"❌ Erro ao tentar plotar os gráficos customizados: {e}")