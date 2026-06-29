# LongFormer/train.py

import os
import sys
import json
import time
import warnings
import random
import pandas as pd
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from transformers import LongformerForSequenceClassification
import matplotlib.pyplot as plt
from tqdm import tqdm

# Mapeia as duas subpastas superiores para os subprocessos herdarem o caminho da raiz corretamente
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from data_loader import TokenDataLoader
from utils import compute_core_metrics, FocalLoss
from set_global_seed import set_global_seed, SEED_GLOBAL

warnings.filterwarnings("ignore", category=UserWarning, message=".*Glyph.*missing from font.*")

def configure_encoder_freezing(model, unfreeze_layers):
    # Por padrão, congela tudo primeiro
    for param in model.parameters():
        param.requires_grad = False
        
    encoder_layers = model.longformer.encoder.layer
    num_layers = len(encoder_layers)
    
    # Se for -1, ativa TODAS as camadas (Treinamento From Scratch)
    if unfreeze_layers == -1:
        print(f"\n🔓 [TRANSFORMER] Descongelando TODO o modelo (-1 detectado). Treinando From Scratch todas as {num_layers} camadas!")
        for layer in encoder_layers:
            for param in layer.parameters():
                param.requires_grad = True
        # Descongela também os embeddings (essencial para treinar do zero)
        for param in model.longformer.embeddings.parameters():
            param.requires_grad = True
            
    elif unfreeze_layers > 0:
        print(f"\n🔓 [TRANSFORMER] Descongelando as {unfreeze_layers} últimas camadas do Encoder:")
        for i in range(min(unfreeze_layers, num_layers)):
            layer_idx = -(i + 1)
            print(f"   -> 🟢 Ativando gradientes para a camada do encoder: {num_layers + layer_idx}")
            for param in encoder_layers[layer_idx].parameters():
                param.requires_grad = True
    else:
        print(f"\n🔒 [TRANSFORMER] Modo Extrator de Features Puro (Todas as {num_layers} camadas do encoder CONGELADAS).")
            
    print(f"🔧 [CLASSIFIER] Descongelando cabeça de classificação linear (classifier).\n")
    for param in model.classifier.parameters():
        param.requires_grad = True

# train.py (Substitua as funções train e validate por estas)

def train(model, loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    total_samples = 0
    
    # Define dinamicamente o tipo de precisão com base no suporte da máquina
    if device.type == 'cuda' and torch.cuda.is_bf16_supported():
        dtype_ativo = torch.bfloat16
    else:
        dtype_ativo = torch.float32

    pbar = tqdm(loader, desc=f"Treinando Ep {epoch}", leave=False)
    for batch_inputs, labels in pbar:
        input_ids = batch_inputs["input_ids"].to(device)
        attention_mask = batch_inputs["attention_mask"].to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        # Autocast com bfloat16 (Não requer GradScaler)
        with torch.amp.autocast(device_type=device.type, dtype=dtype_ativo):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)
        pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
        
    return running_loss / total_samples


def validate(model, loader, criterion, device, epoch, writer):
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_targets, all_predictions = [], []
    
    if device.type == 'cuda' and torch.cuda.is_bf16_supported():
        dtype_ativo = torch.bfloat16
    else:
        dtype_ativo = torch.float32
        
    with torch.no_grad():
        for batch_inputs, labels in loader:
            input_ids = batch_inputs["input_ids"].to(device)
            attention_mask = batch_inputs["attention_mask"].to(device)
            labels = labels.to(device)
            
            # Autocast também na validação para manter consistência e velocidade
            with torch.amp.autocast(device_type=device.type, dtype=dtype_ativo):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                loss = criterion(logits, labels)
            
            running_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
            
            probabilities = torch.softmax(logits, dim=1)
            _, predicted = probabilities.max(1)
            
            all_targets.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            
    val_loss = running_loss / total_samples
    res = compute_core_metrics(y_true=all_targets, y_pred=all_predictions)
    f1_macro = res["f1_macro"]
    recall_c1 = res["nsfw_recall"] 
    
    writer.add_scalar("Loss/Validation", val_loss, epoch)
    writer.add_scalar("Metrics/F1-Macro", f1_macro, epoch)
    return val_loss, f1_macro, recall_c1

def run_training(dataset_path='../../dataset_txt', epochs=100, warmup_epochs=10, 
                 batch_size=12, lr=2e-5, weight_decay=1e-2, patience=40, 
                 unfreeze_layers=2, label_smoothing=0.0, max_sequence_length=4096,
                 loss_type="focal", alpha_focal=0.80, gamma_focal=2.0):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Adicione isso logo após a definição da variável 'device' no seu run_training:
    if device.type == 'cuda' and torch.cuda.is_bf16_supported():
        print("🚀 [PRECISÃO] Hardware suporta bfloat16! Treinamento otimizado ativado.")
    else:
        print("⚠️ [PRECISÃO] bfloat16 não suportado nativamente nesta GPU. Usando float32 padrão.")
        
    # Guardando o dicionário completo para salvar no JSON colhendo a constante SEED_GLOBAL
    hyperparameters = {
        "dataset_path": dataset_path,
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "patience": patience,
        "unfreeze_layers": unfreeze_layers,
        "label_smoothing": label_smoothing,
        "max_sequence_length": max_sequence_length,
        "loss_type": loss_type,
        "alpha_focal": alpha_focal,
        "gamma_focal": gamma_focal,
        "seed": SEED_GLOBAL  # 🟢 Capturado autonomamente do arquivo de configuração pai
    }

    MODEL_NAME = "longformer-base"
    HF_PATH = "allenai/longformer-base-4096"
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pos_fix = f"unfreeze{unfreeze_layers}_bs{batch_size}_lr{lr}_loss_{loss_type}"
    if loss_type == "focal":
        pos_fix += f"_a{alpha_focal}_g{gamma_focal}"
    if label_smoothing != 0:
        pos_fix += f"_lbSmooth{label_smoothing}"
        
    experiment_dir = f"runs/run_{timestamp}_{pos_fix}"
    os.makedirs(experiment_dir, exist_ok=True)
    checkpoint_path = os.path.join(experiment_dir, f"best_model_{MODEL_NAME}.pth")

    # Força o reset completo e determinístico de hardware antes de inicializar os loaders
    set_global_seed()

    loader = TokenDataLoader(dataset_path, batch_size=batch_size, num_workers=4, max_length=max_sequence_length)
    train_loader, train_classes = loader.get_loader('train')
    val_loader, _ = loader.get_loader('val')
    native_tokenizer = loader.collate_fn.tokenizer
    num_classes = len(train_classes)

    if hasattr(train_loader.dataset, 'labels'): train_labels = np.array(train_loader.dataset.labels)
    elif hasattr(train_loader.dataset, 'targets'): train_labels = np.array(train_loader.dataset.targets)
    else: train_labels = np.array([lbl for _, lbl in train_loader.dataset])
        
    contagens = np.bincount(train_labels)
    total_amostras = len(train_labels)
    pesos_suaves = np.sqrt(total_amostras / contagens)
    class_weights = torch.tensor(pesos_suaves / np.mean(pesos_suaves), dtype=torch.float, device=device)

    model = LongformerForSequenceClassification.from_pretrained(HF_PATH, num_labels=num_classes)
    model.resize_token_embeddings(len(native_tokenizer))
    configure_encoder_freezing(model, unfreeze_layers=unfreeze_layers)
    model = model.to(device)

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
    
    if loss_type == "focal":
        criterion = FocalLoss(alpha=alpha_focal, gamma=gamma_focal, label_smoothing=label_smoothing)
        print(f"📊 [LONGFORMER LOSS] FOCAL LOSS ATIVADA | Alpha: {alpha_focal} | Gamma: {gamma_focal}")
    elif loss_type == "weighted_ce":
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
        print("📊 [LONGFORMER LOSS] WEIGHTED CROSS-ENTROPY (RAIZ QUADRADA) ATIVADA")
    elif loss_type == "ce":
        criterion = nn.CrossEntropyLoss(weight=None, label_smoothing=label_smoothing)
        print("📊 [LONGFORMER LOSS] PURE CROSS-ENTROPY ATIVADA")
        
    scheduler_warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
    scheduler_plateau = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=2)
    
    writer = SummaryWriter(log_dir=experiment_dir)
    patience_counter = 0
    best_f1_macro = 0.0
    history_epochs, history_train_loss, history_val_loss, val_f1_history = [], [], [], []

    print("➔" * 70)
    print(f"🔬 DISPARANDO EXP LONGFORMER | LOSS: {loss_type.upper()} | UNFREEZE LAYERS: {unfreeze_layers}")
    print("➔" * 70)

    try:
        for epoch in range(1, epochs + 1):
            current_lr = optimizer.param_groups[0]['lr']
            warmup_tag = " (Warmup)" if epoch <= warmup_epochs else ""
            
            train_loss = train(model, train_loader, criterion, optimizer, device, epoch)
            val_loss, val_f1, val_recall_c1 = validate(model, val_loader, criterion, device, epoch, writer)
            
            print(f"[Época {epoch}]{warmup_tag} LR: {current_lr:.2e} | Train Loss: {train_loss:.4f} | Val F1-Macro: {val_f1:.4f} | Val Recall C1: {val_recall_c1:.4f}")
            writer.add_scalar("Loss/Train", train_loss, epoch)
            writer.add_scalar("Misc/Learning_Rate", current_lr, epoch)
            
            history_epochs.append(epoch)
            history_train_loss.append(train_loss)
            history_val_loss.append(val_loss)
            val_f1_history.append(val_f1)
            
            if epoch <= warmup_epochs:
                scheduler_warmup.step()
            else:
                scheduler_plateau.step(val_f1)
            
            if val_f1 > best_f1_macro:
                best_f1_macro = val_f1
                patience_counter = 0
                torch.save(model.state_dict(), checkpoint_path)
                print(f"   -> 🔥 [RECORDISTA] Novo pico de F1-Macro: {val_f1:.4f}")
            else:
                if epoch > warmup_epochs:
                    patience_counter += 1
                    print(f"   -> Sem melhora no F1-Macro por {patience_counter}/{patience} épocas.")
                    if patience_counter >= patience:
                        print(f"\n🛑 Early Stopping acionado na época {epoch}.")
                        break
                        
    except KeyboardInterrupt:
        print("\n🛑 Interrupção manual detectada! Pulando para salvamento de artefatos...")

    if len(history_epochs) > 0:
        plt.figure(figsize=(8, 5))
        plt.plot(history_epochs, history_train_loss, label='Train Loss', color='#1f77b4', marker='o', markersize=4)
        plt.plot(history_epochs, history_val_loss, label='Val Loss', color='#ff7f0e', marker='o', markersize=4)
        plt.xlabel('Época')
        plt.ylabel('Loss')
        plt.title(f'{loss_type.upper()}')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(experiment_dir, "loss_training_validation.png"), dpi=150)
        plt.close()

        # Salva histórico de métricas por época para comparação entre modelos
        pd.DataFrame({
            "epoch": history_epochs,
            "val_f1_macro": val_f1_history,
            "train_loss": history_train_loss,
            "val_loss": history_val_loss,
        }).to_csv(os.path.join(experiment_dir, "train_logs.csv"), index=False)

    json_path = os.path.join(experiment_dir, "train_hyperparameters.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(hyperparameters, f, indent=4, ensure_ascii=False)
    print(f"🟩 [CONFIG] Dicionário completo de hiperparâmetros salvo em: {json_path}")

    writer.close()
    return experiment_dir