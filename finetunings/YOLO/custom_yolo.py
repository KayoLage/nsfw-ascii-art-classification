# custom_yolo.py

import os
import copy
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn.functional as F

from ultralytics.utils import LOGGER
from ultralytics.models.yolo.classify import ClassificationTrainer, ClassificationValidator

from utils import compute_core_metrics, FocalLoss

# ==============================================================================
# 1. VALIDADOR CUSTOMIZADO (ADAPTADOR)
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
        if not hasattr(self, "best_f1_score"):
            self.best_f1_score = 0.0

    def preprocess(self, batch):
        if getattr(self, "seen", 0) == 0:
            self.all_true = []
            self.all_pred = []
        return super().preprocess(batch)

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)

        # Injeta dinamicamente a loss vinda do utils.py na validação
        if self.trainer is not None:
            targets = batch["cls"]
            wrong_loss = F.cross_entropy(preds, targets)
            correct_loss = self.trainer.compute_loss(preds, batch)
            self.loss = self.loss - wrong_loss + correct_loss

        targets_np = batch["cls"].cpu().view(-1).numpy()
        predictions = preds.argmax(dim=1).cpu().numpy() if isinstance(preds, torch.Tensor) else [int(p.probs.top1) for p in preds]

        self.all_true.extend(targets_np)
        self.all_pred.extend(predictions)

    def get_stats(self):
        y_true = np.array(self.all_true)
        y_pred = np.array(self.all_pred)

        # 🌟 CHAMADA AO MOTOR UNIVERSAL DE MÉTRICAS (Igual ao ViT e ResNet)
        res = compute_core_metrics(y_true=y_true, y_pred=y_pred)
        f1_macro = res["f1_macro"]

        LOGGER.info(
            f"[MÉTRICAS UNIVERSAIS YOLO]\n"
            f" -> F1-Macro:    {f1_macro:.4f}  ← critério de patience\n"
            f" -> F1-Classe 1: {res['nsfw_f1']:.4f}\n"
            f" -> Precision 1: {res['nsfw_precision']:.4f}\n"
            f" -> Recall 1:    {res['nsfw_recall']:.4f}\n"
        )

        if self.trainer is not None and f1_macro > self.best_f1_score:
            prev = self.best_f1_score
            self.best_f1_score = f1_macro
            pasta_pesos = os.path.join(self.save_dir, "weights")
            os.makedirs(pasta_pesos, exist_ok=True)
            
            raw_model = self.trainer.model
            model_to_save = raw_model.module if hasattr(raw_model, "module") else raw_model
            torch.save({"model": copy.deepcopy(model_to_save), "train_args": vars(self.trainer.args)}, os.path.join(pasta_pesos, "best_f1.pt"))
            LOGGER.info(f"🔥 [RECORDISTA] F1-Macro subiu de {prev:.4f} → {f1_macro:.4f} | Melhor modelo salvo!")

        stats = super().get_stats()
        stats["fitness"] = f1_macro
        stats["metrics/f1_macro"] = f1_macro
        stats["metrics/f1_c1"]    = res["nsfw_f1"]
        return stats


# ==============================================================================
# 2. TRAINER CUSTOMIZADO (ADAPTADOR)
# ==============================================================================
class WeightedClassificationTrainer(ClassificationTrainer):
    loss_type = "ce"
    alpha_focal = 0.25
    gamma_focal = 2.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        train_dir = os.path.join(self.args.data, "train")
        classes = sorted([c for c in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, c))])
        
        contagem_por_classe = [len([f for f in os.listdir(os.path.join(train_dir, c)) if os.path.isfile(os.path.join(train_dir, c, f)) and not f.startswith('.')]) for c in classes]
        total_imagens = sum(contagem_por_classe)

        # Pesos para o modo CrossEntropy tradicional
        pesos_suaves = np.sqrt(total_imagens / np.array(contagem_por_classe, dtype=np.float32))
        self.class_weights = torch.tensor((pesos_suaves / np.mean(pesos_suaves)).tolist(), dtype=torch.float32)
        if torch.cuda.is_available():
            self.class_weights = self.class_weights.cuda()

        print("\n" + "=" * 70)
        print(f"📊 [YOLO LOSS] MODE: {self.loss_type.upper()}")
        print("=" * 70 + "\n")

    def compute_loss(self, preds, batch):
        """Chama o arquivo central utils.py ou executa o fallback ponderado."""
        targets = batch["cls"]
        current_smoothing = getattr(self.args, 'label_smoothing', 0.0)
        
        if self.loss_type == "focal":
            # 🌟 CHAMA A CLASSE FOCALLOSS DO UTILS.PY DIRETAMENTE
            focal_fn = FocalLoss(alpha=self.alpha_focal, gamma=self.gamma_focal, label_smoothing=current_smoothing)
            return focal_fn(preds, targets)
        else:
            return F.cross_entropy(preds, targets, weight=self.class_weights.to(preds.dtype), label_smoothing=current_smoothing)

    def get_validator(self):
        self.loss_names = ["loss"]
        return CustomClassificationValidator(self.test_loader, self.save_dir, self.args)
    
    def plot_results(self):
        try:
            super().plot_results()
        except Exception:
            pass
        self._plot_f1_metrics()

    def _plot_f1_metrics(self):
        if not self.csv.exists(): return
        try:
            df = pd.read_csv(self.csv)
            df.columns = df.columns.str.strip()
            epochs = df["epoch"].values
            metrics_to_plot = [("train/loss", "Train Loss"), ("val/loss", "Val Loss"), ("metrics/accuracy_top1", "Val Accuracy Top1"), ("metrics/f1_macro", "Val F1-Macro"), ("metrics/f1_c1", "Val F1 Classe 1")]
            disponiveis = [(col, title) for col, title in metrics_to_plot if col in df.columns]
            
            fig, axes = plt.subplots((len(disponiveis) + 2) // 3, 3, figsize=(15, 4 * ((len(disponiveis) + 2) // 3)), tight_layout=True)
            axes = np.array(axes).flatten()
            for ax, (col, title) in zip(axes, disponiveis):
                vals = df[col].values
                ax.plot(epochs, vals, marker=".", markersize=3, label="raw")
                if len(vals) >= 5:
                    ax.plot(epochs, pd.Series(vals).rolling(5, center=True, min_periods=1).mean().values, linestyle="--", label="smooth")
                ax.set_title(title, fontsize=10, fontweight="bold")
                ax.grid(True, linestyle=":", alpha=0.5)
            for ax in axes[len(disponiveis):]: ax.set_visible(False)
            plt.savefig(self.save_dir / "results_f1_custom.png", dpi=150, bbox_inches="tight")
            plt.close()
        except Exception:
            pass