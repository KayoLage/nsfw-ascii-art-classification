# custom_yolo.py
import os
import copy
import torch
import numpy as np

import torch.nn.functional as F

from ultralytics import YOLO
from ultralytics.utils import LOGGER
from ultralytics.models.yolo.classify import ClassificationTrainer, ClassificationValidator

from sklearn.metrics import f1_score, precision_score, recall_score

# ==============================================================================
# 1. DEFINIÇÃO DO VALIDADOR CUSTOMIZADO
# ==============================================================================
class CustomClassificationValidator(ClassificationValidator):

    def __call__(self, trainer=None, model=None):
        """
        Captura o trainer explicitamente antes que get_stats() seja chamado.
        Em algumas versões do Ultralytics, self.trainer não é setado pelo pai
        antes de get_stats() ser invocado — este override corrige isso.
        """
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
        """Reseta os acumuladores no início de cada rodada de validação."""
        if getattr(self, "seen", 0) == 0:
            self.all_true = []
            self.all_pred = []
        return super().preprocess(batch)

    def update_metrics(self, preds, batch):
        """Captura alvos e predições em cada batch."""
        super().update_metrics(preds, batch)

        targets = batch["cls"].cpu().view(-1).numpy()

        if isinstance(preds, torch.Tensor):
            predictions = preds.argmax(dim=1).cpu().numpy()
        else:
            predictions = [int(p.probs.top1) for p in preds]

        self.all_true.extend(targets)
        self.all_pred.extend(predictions)

    def get_stats(self):
        """
        Calcula métricas e injeta f1_macro como 'fitness'.

        F1-Macro faz a média simples entre as duas classes (sem ponderar pelo
        tamanho), dando peso igual à classe 1 (21%) e à classe 0 (79%).
        Com isso, um modelo que chuta tudo como classe 0 tira ~0.43 de F1-Macro,
        forçando o patience a só melhorar quando a classe 1 for bem detectada.

        O Ultralytics usa a chave 'fitness' do dict retornado por get_stats()
        para controlar patience e salvar o best.pt nativo:
            fitness = metrics.pop("fitness", ...)   ← trainer.py
        """
        y_true = np.array(self.all_true)
        y_pred = np.array(self.all_pred)

        total_pred_1 = int(np.sum(y_pred == 1))
        total_real_1 = int(np.sum(y_true == 1))
        LOGGER.info(
            f"\n[DEBUG VALIDAÇÃO] Amostras Reais da Classe 1: {total_real_1} "
            f"| Predições feitas como Classe 1: {total_pred_1}"
        )

        f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
        f1_c1    = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        prec     = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        rec      = recall_score(y_true, y_pred, pos_label=1, zero_division=0)

        LOGGER.info(
            f"[MÉTRICAS]\n"
            f" -> F1-Macro:    {f1_macro:.4f}  ← métrica de patience\n"
            f" -> F1-Classe 1: {f1_c1:.4f}\n"
            f" -> Precision:   {prec:.4f}\n"
            f" -> Recall:      {rec:.4f}\n"
        )

        # --- CHECKPOINT PELO MELHOR F1-MACRO ---
        if getattr(self, "training", False):
            if f1_macro > self.best_f1_score:
                prev = self.best_f1_score
                self.best_f1_score = f1_macro

                pasta_pesos = os.path.join(self.save_dir, "weights")
                os.makedirs(pasta_pesos, exist_ok=True)
                ckpt_path = os.path.join(pasta_pesos, "best_f1.pt")

                # Desembrulha DataParallel/DistributedDataParallel se existir
                # (equivalente ao de_parallel do Ultralytics, sem precisar importar)
                raw_model = self.trainer.model
                model_to_save = raw_model.module if hasattr(raw_model, "module") else raw_model

                # Salva com train_args para que YOLO(model_path) saiba que a
                # task é 'classify' ao carregar — sem isso, cai no predictor
                # de detecção e quebra com IndexError no NMS.
                torch.save(
                    {
                        "model": copy.deepcopy(model_to_save),
                        "train_args": vars(self.trainer.args),
                    },
                    ckpt_path,
                )
                LOGGER.info(
                    f"🔥 [RECORDISTA] F1-Macro subiu de {prev:.4f} → {f1_macro:.4f} | Melhor modelo salvo!"
                )

        # Obtém o dict padrão do pai (contém top1, top5, fitness=top1)
        # e substitui 'fitness' pelo nosso f1_macro para o patience usar.
        stats = super().get_stats()
        stats["fitness"] = f1_macro
        return stats


# ==============================================================================
# 2. DEFINIÇÃO DO TRAINER CUSTOMIZADO
# ==============================================================================
class WeightedClassificationTrainer(ClassificationTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        num_classe_0 = 2157
        num_classe_1 = 163
        total = num_classe_0 + num_classe_1

        w0 = total / (2.0 * num_classe_0)
        w1 = total / (2.0 * num_classe_1)

        self.class_weights = torch.tensor([w0, w1], dtype=torch.float32)
        if torch.cuda.is_available():
            self.class_weights = self.class_weights.cuda()

        print(f"\n[CUSTOM TRAINER] Pesos -> Classe 0: {w0:.4f} | Classe 1: {w1:.4f}\n")

    def compute_loss(self, preds, batch):
        """Aplica class weights na Cross Entropy."""
        targets = batch["cls"]
        return F.cross_entropy(preds, targets, weight=self.class_weights)

    def get_validator(self):
        """Injeta o validador customizado."""
        self.loss_names = ["loss"]
        return CustomClassificationValidator(self.test_loader, self.save_dir, self.args)