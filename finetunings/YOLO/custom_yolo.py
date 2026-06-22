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

# Importação unificada das funções e classes centrais do utils.py
from utils import compute_core_metrics, FocalLoss, calculate_dataset_class_weights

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
        # Listas para acumular os valores brutos da NOSSA loss nesta época de validação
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
        # Executa a validação padrão do YOLO (deixamos ele quieto no canto dele)
        super().update_metrics(preds, batch)

        # 🌟 CALCULA A NOSSA LOSS REAL DA RODADA PARA O NOSSO GRÁFICO
        if self.trainer is not None:
            with torch.no_grad():
                current_loss = self.trainer.compute_loss(preds, batch)
                self.epoch_loss_values.append(current_loss.item())

        targets_np = batch["cls"].cpu().view(-1).numpy()
        predictions = preds.argmax(dim=1).cpu().numpy() if isinstance(preds, torch.Tensor) else [int(p.probs.top1) for p in preds]

        self.all_true.extend(targets_np)
        self.all_pred.extend(predictions)

    def get_stats(self):
        y_true = np.array(self.all_true)
        y_pred = np.array(self.all_pred)

        # Chamada unificada ao motor universal de métricas
        res = compute_core_metrics(y_true=y_true, y_pred=y_pred)
        f1_macro = res["f1_macro"]

        # Calcula a média real da NOSSA loss nessa época de validação
        mean_val_loss = np.mean(self.epoch_loss_values) if self.epoch_loss_values else 0.0
        
        # Guarda a loss real no trainer para podermos plotar depois
        if self.trainer is not None:
            if not hasattr(self.trainer, "custom_val_losses"):
                self.trainer.custom_val_losses = []
            self.trainer.custom_val_losses.append(mean_val_loss)

        LOGGER.info(
            f"[MÉTRICAS UNIVERSAIS YOLO]\n"
            f" -> Loss Real Val: {mean_val_loss:.4f}\n"
            f" -> F1-Macro:      {f1_macro:.4f}  ← critério de patience\n"
            f" -> F1-Classe 1:   {res['nsfw_f1']:.4f}\n"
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
        
        pesos = calculate_dataset_class_weights(self.args.data)
        self.class_weights = torch.tensor(pesos, dtype=torch.float32)
        if torch.cuda.is_available():
            self.class_weights = self.class_weights.cuda()

        # Listas para salvar o histórico dos nossos próprios gráficos de loss
        self.custom_train_losses = []
        self.custom_val_losses = []

        print("\n" + "=" * 70)
        print(f"📊 [YOLO LOSS] MODE: {self.loss_type.upper()} | WEIGHTS: {pesos}")
        print("=" * 70 + "\n")

    def compute_loss(self, preds, batch):
        targets = batch["cls"]
        current_smoothing = getattr(self.args, 'label_smoothing', 0.0)
        
        if self.loss_type == "focal":
            focal_fn = FocalLoss(alpha=self.alpha_focal, gamma=self.gamma_focal, label_smoothing=current_smoothing)
            loss = focal_fn(preds, targets)
        else:
            loss = F.cross_entropy(preds, targets, weight=self.class_weights.to(preds.dtype), label_smoothing=current_smoothing)
            
        # Salva a loss de treino atual (apenas se o modelo estiver em modo de treino)
        if self.model.training:
            self.custom_train_losses.append(loss.item())
            
        return loss

    def get_validator(self):
        self.loss_names = ["loss"]
        return CustomClassificationValidator(self.test_loader, self.save_dir, self.args)
    
    def plot_results(self):
        # Roda a plotagem padrão do YOLO
        try:
            super().plot_results()
        except Exception:
            pass
        # 🔥 Roda a NOSSA plotagem científica customizada e limpa
        self._plot_custom_loss_curves()

    def _plot_custom_loss_curves(self):
        """ Gera curvas de loss perfeitas usando estritamente as nossas perdas calculadas """
        try:
            if not self.custom_train_losses:
                return

            # Agrupa as perdas de treino por época (o YOLO roda N lotes por época)
            # Como sabemos o número de épocas salvando pelo CSV ou pelo histórico:
            df_yolo = pd.read_csv(self.csv)
            df_yolo.columns = df_yolo.columns.str.strip()
            total_epochs = len(df_yolo)
            
            # Divide os steps de treino igualmente pelo número de épocas para tirar a média
            steps_per_epoch = len(self.custom_train_losses) // total_epochs
            if steps_per_epoch == 0: steps_per_epoch = 1
            
            train_loss_epochs = [
                np.mean(self.custom_train_losses[i * steps_per_epoch : (i + 1) * steps_per_epoch])
                for i in range(total_epochs)
            ]
            
            epochs = np.arange(1, total_epochs + 1)

            # Plota o gráfico definitivo de Loss unificado
            plt.figure(figsize=(10, 6))
            plt.plot(epochs, train_loss_epochs, label="Nossa Loss de Treino", color="#1f77b4", linewidth=2)
            
            if len(self.custom_val_losses) == total_epochs:
                plt.plot(epochs, self.custom_val_losses, label="Nossa Loss de Validação", color="#d62728", marker="o", markersize=4, linewidth=2)
            
            plt.xlabel("Épocas", fontsize=12)
            plt.ylabel("Valor da Perda (Loss)", fontsize=12)
            plt.title(f"Curva de Aprendizado Customizada ({self.loss_type.upper()})", fontsize=14, fontweight="bold")
            plt.legend(fontsize=11)
            plt.grid(True, linestyle="--", alpha=0.5)
            
            # Salva direto na pasta de resultados da rodada atual
            plt.savefig(self.save_dir / "results_loss_custom.png", dpi=300, bbox_inches="tight")
            plt.close()
            LOGGER.info(f"🖼️ [SÚMULA] Gráfico científico customizado salvo em: {self.save_dir / 'results_loss_custom.png'}")
        except Exception as e:
            LOGGER.error(f"⚠️ Erro ao plotar gráfico customizado: {e}")