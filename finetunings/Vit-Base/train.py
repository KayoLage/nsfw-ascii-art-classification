# train.py
import os
import json
import time
import torch
import random
import evaluate
import numpy as np
import transformers
from datetime import datetime
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from transformers import ViTImageProcessor, ViTForImageClassification, TrainingArguments, EarlyStoppingCallback

# Importando seus módulos locais customizados e o motor universal
from losses import CustomLossTrainer
from logger import VisualLogCallback
from data_loader import get_prepared_dataset, collate_fn
from utils import compute_core_metrics, FocalLoss

# Silenciar logs redundantes e avisos padrões do Hugging Face no terminal
transformers.utils.logging.set_verbosity_error()

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ==============================================================================
# FUNÇÃO CENTRAL DE ORQUESTRAÇÃO DO ViT
# ==============================================================================
def run_training(data_dir="../../dataset_yolo_res224", 
                 model_name="AdamCodd/vit-base-nsfw-detector",
                 epochs=200, 
                 batch_size=32, 
                 lr=5e-5, 
                 weight_decay=1e-2, 
                 lr_scheduler="cosine",
                 loss_type="focal", 
                 label_smoothing=0.0, 
                 alpha_focal=0.80, 
                 gamma_focal=2.0,
                 early_stopping_patience=40, 
                 unfreeze_blocks=2):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42) # Garante a mesma inicialização e ordem de batches para comparação justa

    # Carrega e prepara o dataset para o modelo atual
    processor = ViTImageProcessor.from_pretrained(model_name)
    prepared_ds = get_prepared_dataset(data_dir=data_dir, processor=processor)
    
    timestamp_pipeline = datetime.now().strftime("%Y%m%d_%H%M%S")
    hyperparams_str = f"ep{epochs}_bs{batch_size}_lr{lr}_unfreeze{unfreeze_blocks}_loss_{loss_type}"
    run_name = f"run_{timestamp_pipeline}_{hyperparams_str}"
    
    OUTPUT_DIR = f"./runs/{run_name}"
    LOGS_DIR = f"./runs/{run_name}/logs"
    print(f"📁 Pasta de saída mapeada: {OUTPUT_DIR}\n")
    
    t_inicio = time.time()
    
    # Carrega os pesos limpos do modelo (Evita sangramento de pesos entre as runs)
    model = ViTForImageClassification.from_pretrained(
        model_name, 
        num_labels=2, 
        ignore_mismatched_sizes=True 
    )
    
    # Estratégia Dinâmica de Congelamento do Backbone
    for param in model.vit.parameters():
        param.requires_grad = False

    NUM_TOTAL_BLOCKS = 12 
    if unfreeze_blocks > 0:
        blocos_para_descongelar = list(range(NUM_TOTAL_BLOCKS - unfreeze_blocks, NUM_TOTAL_BLOCKS))
        print(f"🔓 [BACKBONE] Descongelando os {unfreeze_blocks} últimos blocos do Encoder: {blocos_para_descongelar}")
        
        cont_params = 0
        for name, param in model.vit.named_parameters():
            if any(f"layer.{b}." in name for b in blocos_para_descongelar):
                param.requires_grad = True
                cont_params += 1
                
        for name, param in model.vit.named_parameters():
            if "layernorm" in name:
                param.requires_grad = True
        print(f"   -> 🟢 {cont_params} tensores liberados para treino no backbone.")
    else:
        print("🔒 [BACKBONE] Encoder 100% congelado (Feature Extraction pura).")

    for param in model.classifier.parameters():
        param.requires_grad = True
    print("🔧 [CLASSIFIER] Cabeça linear de classificação aberta.\n")
    
    def compute_metrics(p):
        predictions = np.argmax(p.predictions, axis=1)
        references = p.label_ids
        # Chama o motor universal de métricas direto do utils.py
        return compute_core_metrics(y_true=references, y_pred=predictions)

    # Configuração dos Argumentos do Trainer
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=batch_size,     
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",              
        save_strategy="epoch",              
        logging_strategy="epoch",                             
        learning_rate=lr,                 
        lr_scheduler_type=lr_scheduler,     
        weight_decay=weight_decay,
        num_train_epochs=epochs,                
        fp16=True,                          
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",   
        greater_is_better=True,
        report_to="tensorboard",
        logging_dir=LOGS_DIR,
        disable_tqdm=True  
    )

    trainer = CustomLossTrainer(
        model=model,
        args=training_args,
        loss_type=loss_type,
        alpha_focal=alpha_focal,
        gamma_focal=gamma_focal,
        label_smoothing=label_smoothing,
        train_dataset=prepared_ds["train"],
        eval_dataset=prepared_ds["validation"] if "validation" in prepared_ds else prepared_ds["test"],
        processing_class=processor,          
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=early_stopping_patience),
            VisualLogCallback()  
        ]
    )

    # Execução do Treinamento
    print("🔥 Iniciando treinamento...")
    trainer.train()

    # Extração e Salvamento da Curva de Loss Alinhada por Época
    print("\n📉 Gerando gráfico Treino vs Validação...")
    log_history = trainer.state.log_history
    train_steps, train_losses = [], []
    val_steps, val_losses = [], []

    for log in log_history:
        if "loss" in log and "eval_loss" not in log:
            train_steps.append(log["step"])
            train_losses.append(log["loss"])
        elif "eval_loss" in log:
            val_steps.append(log["step"])
            val_losses.append(log["eval_loss"])

    if len(train_losses) > 0 and len(val_losses) > 0:
        plt.figure(figsize=(10, 6))
        plt.plot(train_steps, train_losses, label="Loss de Treino", color="#1f77b4", alpha=0.6, linewidth=2)
        plt.plot(val_steps, val_losses, label="Loss de Validação", color="#d62728", marker="o", markersize=6, linewidth=2)
        plt.xlabel("Iterações (Steps)", fontsize=12)
        plt.ylabel("Valor da Loss", fontsize=12)
        plt.title(f"Curva de Aprendizado - Treino vs Validação ({loss_type.upper()}) | Unfreeze: {unfreeze_blocks}", fontsize=14, fontweight="bold")
        plt.legend(fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.5)
        loss_curve_path = os.path.join(OUTPUT_DIR, "loss_curve.png")
        plt.savefig(loss_curve_path, bbox_inches="tight", dpi=300)
        plt.close()

    # Avaliação Definitiva no Conjunto de Teste (Utilizando o Melhor Checkpoint restaurado)
    print("🎯 Avaliando o melhor checkpoint no split de teste...")
    predictions_output = trainer.predict(prepared_ds["test"])
    logits = predictions_output.predictions
    references = predictions_output.label_ids
    predictions = np.argmax(logits, axis=1)

    # 🌟 EXTRAÇÃO UNIFORME VIA UTILS.PY (Garante o mesmo critério científico das outras redes)
    test_res = compute_core_metrics(y_true=references, y_pred=predictions)
    f1_macro = test_res["f1_macro"]

    test_metrics_json = {
        "f1_macro": test_res["f1_macro"],
        "accuracy": test_res["accuracy"],
        "precision_class_0": test_res["sfw_precision"],
        "precision_class_1": test_res["nsfw_precision"],
        "recall_class_0": test_res["sfw_recall"],
        "recall_class_1": test_res["nsfw_recall"]
    }

    json_path = os.path.join(OUTPUT_DIR, "test_metrics.json")
    with open(json_path, "w") as f:
        json.dump(test_metrics_json, f, indent=4)

    # Renderização Gráfica da Matriz de Confusão
    cm = confusion_matrix(references, predictions, labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["SFW (0)", "NSFW (1)"])
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title(f"Matriz de Confusão - Unfreeze: {unfreeze_blocks} ({loss_type.upper()})")
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, bbox_inches="tight", dpi=300)
    plt.close()

    # Salva Pesos Finais do Melhor Modelo para Inferência
    EXEC_BEST_DIR = os.path.join(OUTPUT_DIR, "best_model")
    trainer.save_model(EXEC_BEST_DIR)
    processor.save_pretrained(EXEC_BEST_DIR)
    
    return OUTPUT_DIR, f1_macro