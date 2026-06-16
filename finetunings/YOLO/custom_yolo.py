# custom_yolo.py
import os
import copy
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
        """Captura alvos e predições em cada batch e sincroniza a loss de validação."""
        # 1. Deixa o Ultralytics rodar a lógica nativa (calcula top1, top5 e acumula a loss ERRADA)
        super().update_metrics(preds, batch)

        # 2. Corrige a loss acumulada no self.loss
        if self.trainer is not None:
            targets = batch["cls"]
            
            # Calcula a loss padrão que o super() acabou de somar
            wrong_loss = F.cross_entropy(preds, targets)
            
            # Reutiliza a sua função customizada (com pesos + label smoothing)
            correct_loss = self.trainer.compute_loss(preds, batch)
            
            # Remove a errada e adiciona a correta na métrica oficial do gráfico
            self.loss = self.loss - wrong_loss + correct_loss

        # 3. Mantém o seu mapeamento original para o F1-Macro
        targets_np = batch["cls"].cpu().view(-1).numpy()
        if isinstance(preds, torch.Tensor):
            predictions = preds.argmax(dim=1).cpu().numpy()
        else:
            predictions = [int(p.probs.top1) for p in preds]

        self.all_true.extend(targets_np)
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

        # --- CHECKPOINT PELO MELHOR F1-MACRO --- #
        if self.trainer is not None:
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

        stats["metrics/f1_macro"]      = f1_macro
        stats["metrics/f1_c1"]         = f1_c1
        stats["metrics/precision_c1"]  = prec
        stats["metrics/recall_c1"]     = rec

        return stats
    


# ==============================================================================
# 2. DEFINIÇÃO DO TRAINER CUSTOMIZADO
# ==============================================================================
class WeightedClassificationTrainer(ClassificationTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # 1. Recupera o caminho do dataset passado no model.train(data=...)
        dataset_raiz = self.args.data
        train_dir = os.path.join(dataset_raiz, "train")

        if not os.path.exists(train_dir):
            raise FileNotFoundError(
                f"❌ [CUSTOM TRAINER] Pasta de treino não encontrada em: {train_dir}. "
                f"Verifique o caminho do seu dataset."
            )

        # 2. Varre as subpastas para mapear as classes e contar os arquivos
        classes = sorted([c for c in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, c))])
        
        contagem_por_classe = []
        for classe in classes:
            classe_path = os.path.join(train_dir, classe)
            # Conta apenas arquivos reais, ignorando arquivos ocultos (ex: .DS_Store)
            qtd = len([f for f in os.listdir(classe_path) if os.path.isfile(os.path.join(classe_path, f)) and not f.startswith('.')])
            contagem_por_classe.append(qtd)

        total_imagens = sum(contagem_por_classe)
        num_classes = len(classes)

        if total_imagens == 0:
            raise ValueError(f"❌ [CUSTOM TRAINER] Nenhuma imagem encontrada dentro de {train_dir}")

        # 3. Calcula os pesos baseados na frequência inversa de forma dinâmica
        pesos = []
        for qtd in contagem_por_classe:
            # Fórmula padrão: total / (num_classes * qtd_da_classe)
            w = total_imagens / (float(num_classes) * qtd) if qtd > 0 else 1.0
            pesos.append(w)

        # 4. Transfere os pesos para o tensor do PyTorch e joga para a GPU (se disponível)
        self.class_weights = torch.tensor(pesos, dtype=torch.float32)
        if torch.cuda.is_available():
            self.class_weights = self.class_weights.cuda()

        # 5. Log limpo no terminal para você acompanhar o setup inicial do treino
        print("\n" + "=" * 70)
        print("📊 [CUSTOM TRAINER] BALANCIAMENTO DE LOSS CALCULADO DINAMICAMENTE")
        print("=" * 70)
        for cls_name, qtd, peso in zip(classes, contagem_por_classe, pesos):
            print(f"  └── Classe [{cls_name}]: {qtd} imagens | Peso na Loss: {peso:.4f}")
        print("=" * 70 + "\n")

    def compute_loss(self, preds, batch):
        targets = batch["cls"]
        return F.cross_entropy(
            preds,
            targets,
            weight=self.class_weights.to(preds.dtype),  # 🔥 CORREÇÃO: Garante o mesmo dtype (Float ou Half)
            label_smoothing=0.1
        )

    def get_validator(self):
        """Injeta o validador customizado."""
        self.loss_names = ["loss"]
        return CustomClassificationValidator(self.test_loader, self.save_dir, self.args)
    
    def plot_results(self):
        """Sobrescreve a plotagem para garantir que os gráficos sejam gerados sem travar."""
        # 1. Tenta rodar o plot nativo do YOLO de forma isolada para não derrubar o código
        try:
            super().plot_results()
        except Exception as e:
            LOGGER.warning(f"⚠️ O plot nativo do YOLO falhou (esperado devido às colunas customizadas): {e}")
        
        # 2. Força a execução do nosso plot customizado com métricas F1
        self._plot_f1_metrics()

    def _plot_f1_metrics(self):
        file = self.csv  # Caminho para o results.csv gerado pelo instalador
        if not file.exists():
            LOGGER.warning(f"⚠️ CSV de resultados não encontrado em: {file}")
            return

        try:
            df = pd.read_csv(file)
            
            # 🔥 CORREÇÃO CRÍTICA: Remove os espaços em branco que o YOLO injeta no cabeçalho
            df.columns = df.columns.str.strip()
            epochs = df["epoch"].values

            metrics_to_plot = [
                ("train/loss",              "Train Loss"),
                ("val/loss",                "Val Loss"),
                ("metrics/accuracy_top1",   "Val Accuracy Top1"),
                ("metrics/f1_macro",        "Val F1-Macro (Fitness)"),
                ("metrics/f1_c1",           "Val F1 Classe 1"),
                ("metrics/recall_c1",       "Val Recall Classe 1"),
            ]

            # Filtra apenas as colunas que realmente foram mapeadas com sucesso
            disponíveis = [(col, title) for col, title in metrics_to_plot if col in df.columns]
            
            if len(disponíveis) == 0:
                LOGGER.warning(f"⚠️ Nenhuma coluna compatível achada. Colunas no CSV: {list(df.columns)}")
                return

            n = len(disponíveis)
            cols = 3
            rows = (n + cols - 1) // cols

            fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows), tight_layout=True)
            axes = np.array(axes).flatten()

            for ax, (col, title) in zip(axes, disponíveis):
                vals = df[col].values
                ax.plot(epochs, vals, marker=".", markersize=3, linewidth=1, label="raw")
                
                # Aplica linha suavizada se houver histórico suficiente
                if len(vals) >= 5:
                    smooth = pd.Series(vals).rolling(5, center=True, min_periods=1).mean().values
                    ax.plot(epochs, smooth, linewidth=2, linestyle="--", label="smooth")
                
                ax.set_title(title, fontsize=10, fontweight="bold")
                ax.set_xlabel("Época")
                ax.legend(fontsize=7)
                ax.grid(True, linestyle=":", alpha=0.5)

            # Desativa os subplots vazios do grid
            for ax in axes[n:]:
                ax.set_visible(False)

            save_path = self.save_dir / "results_f1_custom.png"
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close()
            LOGGER.info(f"🔥 [SUCESSO] Gráfico F1 customizado salvo em: {save_path}")

        except Exception as e:
            LOGGER.warning(f"⚠️ Falha fatal ao renderizar o gráfico customizado: {e}")