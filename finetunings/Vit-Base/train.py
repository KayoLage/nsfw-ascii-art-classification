# train.py
import os
import glob
import json
import time
import shutil
import torch
import random
import numpy as np
import transformers
from datetime import datetime
import matplotlib.pyplot as plt
from transformers import (
    ViTImageProcessor, ViTForImageClassification,
    EarlyStoppingCallback, TrainerCallback, TrainerState, TrainerControl
)

# Importações customizadas do ecossistema local
from custom_trainer import CustomLossTrainer, CustomTrainingArguments
from logger import VisualLogCallback
from data_loader import get_prepared_dataset, collate_fn
from utils import compute_core_metrics

transformers.utils.logging.set_verbosity_error()

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==============================================================================
# CALLBACK: SALVA HIPERPARÂMETROS DE CADA TRIAL INDIVIDUAL EM JSON
# ==============================================================================
class TrialLifecycleLoggerCallback(TrainerCallback):
    """
    Audita e escreve no disco as configurações completas de cada Trial do Optuna.
    Grava no início do treino (reproducibilidade garantida) e atualiza com o score no final.
    """
    def __init__(self, global_output_dir):
        self.global_output_dir = global_output_dir
        self.trials_dir = os.path.join(self.global_output_dir, "trials_history")
        os.makedirs(self.trials_dir, exist_ok=True)
        self.current_trial_idx = 0

    def on_train_begin(self, args, state, control, **kwargs):
        self.current_trial_idx += 1
        trial_name = getattr(state, "trial_name", f"trial_{self.current_trial_idx}")
        
        self.current_trial_data = {
            "trial_id": trial_name,
            "timestamp_start": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "status": "Running/Interrupted",
            "best_eval_f1_macro": None,
            "hyperparameters": {
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "loss_type": getattr(args, "loss_type", "ce"), # 🌟 Padronizado default para "ce"
                "alpha_focal": getattr(args, "alpha_focal", None),
                "gamma_focal": getattr(args, "gamma_focal", None),
                "label_smoothing": getattr(args, "label_smoothing", None),
                "unfreeze_blocks": getattr(args, "unfreeze_blocks", None),
                "batch_size": args.per_device_train_batch_size,
                "max_epochs_allowed": args.num_train_epochs
            }
        }
        with open(os.path.join(self.trials_dir, f"{trial_name}.json"), "w") as f:
            json.dump(self.current_trial_data, f, indent=4)

    def on_train_end(self, args, state, control, **kwargs):
        trial_name = getattr(state, "trial_name", f"trial_{self.current_trial_idx}")
        best_f1 = -1.0
        for log in state.log_history:
            if "eval_f1_macro" in log:
                if log["eval_f1_macro"] > best_f1:
                    best_f1 = log["eval_f1_macro"]

        self.current_trial_data["status"] = "Success" if best_f1 != -1.0 else "Completed (No Eval Metrics)"
        self.current_trial_data["best_eval_f1_macro"] = best_f1
        self.current_trial_data["timestamp_end"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(os.path.join(self.trials_dir, f"{trial_name}.json"), "w") as f:
            json.dump(self.current_trial_data, f, indent=4)
        print(f"📝 [AUDITORIA] Resultado do {trial_name} salvo com sucesso in json.")


# ==============================================================================
# CALLBACK: RASTREIA A MELHOR ÉPOCA HISTÓRICA E FAZ FAXINA DE CHECKPOINTS
# ==============================================================================
class BestEpochTrackerCallback(TrainerCallback):
    def __init__(self):
        self.best_f1 = -1.0
        self.best_epoch = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        f1 = metrics.get("eval_f1_macro", -1.0)
        if f1 > self.best_f1:
            self.best_f1 = f1
            self.best_epoch = int(round(state.epoch))

    def on_train_end(self, args, state, control, **kwargs):
        checkpoints = glob.glob(os.path.join(args.output_dir, "checkpoint-*"))
        for ckpt in checkpoints:
            shutil.rmtree(ckpt, ignore_errors=True)
        if checkpoints:
            print(f"🧹 {len(checkpoints)} checkpoint(s) intermediário(s) limpo(s).")


# ==============================================================================
# CORE PIPELINE EXECUTIVE
# ==============================================================================
def run_training(data_dir="../../dataset_yolo_res224",
                 model_name="AdamCodd/vit-base-nsfw-detector",
                 epochs=150,
                 trial_epochs=50,
                 batch_size=32,
                 early_stopping_payout=40,
                 trial_early_stopping=12,
                 unfreeze_blocks=2,
                 n_trials=10):

    set_seed(42)
    processor = ViTImageProcessor.from_pretrained(model_name)
    prepared_ds = get_prepared_dataset(data_dir=data_dir, processor=processor)

    timestamp_pipeline = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR = f"./runs/optuna_pipeline_{timestamp_pipeline}"
    LOGS_DIR = f"{OUTPUT_DIR}/logs"
    
    def model_init(trial=None):
        model = ViTForImageClassification.from_pretrained(
            model_name, num_labels=2, ignore_mismatched_sizes=True
        )
        
        if trial is not None and hasattr(trial, "suggest_int"):
            current_unfreeze = trial.suggest_int("unfreeze_blocks", 0, 4)
        else:
            current_unfreeze = training_args.unfreeze_blocks

        for param in model.vit.parameters():
            param.requires_grad = False

        if current_unfreeze > 0:
            NUM_TOTAL_BLOCKS = 12
            blocos_para_descongelar = list(range(NUM_TOTAL_BLOCKS - current_unfreeze, NUM_TOTAL_BLOCKS))
            print(f"🔓 [MODEL_INIT] Descongelando {current_unfreeze} blocos do Encoder: {blocos_para_descongelar}")
            for name, param in model.vit.named_parameters():
                if any(f"layers.{b}." in name for b in blocos_para_descongelar) or "layernorm" in name:
                    param.requires_grad = True

        for param in model.classifier.parameters():
            param.requires_grad = True
        return model

    def compute_metrics(p):
        predictions = np.argmax(p.predictions, axis=1)
        return compute_core_metrics(y_true=p.label_ids, y_pred=predictions)

    training_args = CustomTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        learning_rate=5e-5, 
        num_train_epochs=trial_epochs,
        bf16=True,           
        torch_compile=False,           
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=1,
        report_to="none",    
        disable_tqdm=True,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
    )

    best_epoch_tracker = BestEpochTrackerCallback()
    trial_lifecycle_logger = TrialLifecycleLoggerCallback(global_output_dir=OUTPUT_DIR)
    trial_es_callback = EarlyStoppingCallback(early_stopping_patience=trial_early_stopping)

    trainer = CustomLossTrainer(
        model_init=model_init,
        args=training_args,
        train_dataset=prepared_ds["train"],
        eval_dataset=prepared_ds["validation"] if "validation" in prepared_ds else prepared_ds["test"],
        processing_class=processor,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
        callbacks=[trial_es_callback, best_epoch_tracker, trial_lifecycle_logger]
    )

    def optuna_hp_space(trial):
        hp = {
            "unfreeze_blocks": trial.suggest_int("unfreeze_blocks", 0, 4),
            "learning_rate": trial.suggest_float("learning_rate", 3e-5, 1e-4, log=True),
            "weight_decay": 5e-2,
            # 🌟 Modificado de "weighted_ce" para "ce", espelhando simetricamente o comportamento do YOLO
            "loss_type": trial.suggest_categorical("loss_type", ["focal", "ce"]),
        }
        if hp["loss_type"] == "focal":
            hp["alpha_focal"] = trial.suggest_float("alpha_focal", 0.50, 0.85)
            hp["gamma_focal"] = trial.suggest_float("gamma_focal", 1.0, 2.0)
        return hp

    print(f"🔥 Ativando Busca de Hiperparâmetros ({n_trials} Trials de até {trial_epochs} épocas)...")
    best_run = trainer.hyperparameter_search(
        direction="maximize",
        backend="optuna",
        hp_space=optuna_hp_space,
        n_trials=n_trials
    )

    # ==============================================================================
    # FASE DEFINITIVA: TREINAMENTO LONGO DE CONVERGÊNCIA MÁXIMA
    # ==============================================================================
    print("\n🏆 BUSCA CONCLUÍDA. MELHORES HIPERPARÂMETROS EXTRAÍDOS:")
    print(json.dumps(best_run.hyperparameters, indent=4))
    print("\n⚡ Iniciando Treinamento Definitivo de Longo Prazo...")
    
    for k, v in best_run.hyperparameters.items():
        setattr(training_args, k, v)
        
    training_args.num_train_epochs = epochs 
    training_args.report_to = ["tensorboard"]
    training_args.logging_dir = LOGS_DIR
    
    final_es_callback = EarlyStoppingCallback(early_stopping_patience=early_stopping_payout)

    final_trainer = CustomLossTrainer(
        model=model_init(),
        args=training_args,
        train_dataset=prepared_ds["train"],
        eval_dataset=prepared_ds["validation"] if "validation" in prepared_ds else prepared_ds["test"],
        processing_class=processor,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
        callbacks=[final_es_callback, VisualLogCallback(), best_epoch_tracker]
    )

    final_trainer.train()

    # ==============================================================================
    # EXTRAÇÃO E EXTRAVASÃO DE CURVAS GRÁFICAS (LOSS E F1-MACRO HISTÓRICO)
    # ==============================================================================
    log_history = final_trainer.state.log_history
    train_steps, train_losses = [], []
    val_steps, val_losses = [], []
    val_f1_steps, val_f1_scores = [], []

    for log in log_history:
        if "loss" in log and "eval_loss" not in log:
            train_steps.append(log["step"])
            train_losses.append(log["loss"])
        elif "eval_loss" in log:
            val_steps.append(log["step"])
            val_losses.append(log["eval_loss"])
        
        if "eval_f1_macro" in log:
            val_f1_steps.append(log["step"])
            val_f1_scores.append(log["eval_f1_macro"])

    if train_losses and val_losses:
        plt.figure(figsize=(10, 6))
        plt.plot(train_steps, train_losses, label="Loss de Treino", color="#1f77b4", alpha=0.6, linewidth=2)
        plt.plot(val_steps, val_losses, label="Loss de Validação", color="#d62728", marker="o", markersize=5, linewidth=2)
        plt.xlabel("Iterações (Steps)", fontsize=12)
        plt.ylabel("Valor da Loss", fontsize=12)
        plt.title("Curva de Aprendizado Definitiva - Loss", fontsize=14, fontweight="bold")
        plt.legend(fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), bbox_inches="tight", dpi=300)
        plt.close()

    if val_f1_scores:
        plt.figure(figsize=(10, 6))
        plt.plot(val_f1_steps, val_f1_scores, label="F1-Macro (Validação)", color="#2ca02c", marker="s", markersize=5, linewidth=2)
        plt.xlabel("Iterações (Steps)", fontsize=12)
        plt.ylabel("Score F1-Macro", fontsize=12)
        plt.title("Evolução Histórica do F1-Macro de Validação", fontsize=14, fontweight="bold")
        plt.legend(fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(OUTPUT_DIR, "f1_macro_curve.png"), bbox_inches="tight", dpi=300)
        plt.close()

    best_ep = best_epoch_tracker.best_epoch
    EXEC_BEST_DIR = os.path.join(OUTPUT_DIR, f"best_f1_ep{best_ep}")
    final_trainer.save_model(EXEC_BEST_DIR)
    processor.save_pretrained(EXEC_BEST_DIR)
    
    print(f"\n🎉 Treinamento Concluído com Sucesso! Pesos definitivos em: '{EXEC_BEST_DIR}'")
    return OUTPUT_DIR, EXEC_BEST_DIR