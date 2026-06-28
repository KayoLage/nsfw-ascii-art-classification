# ResNet/train.py

import os
import sys
import json
import random
import pandas as pd
from pathlib import Path
from datetime import datetime
import numpy as np
from math import ceil
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

from torch.amp import autocast
from data_loader import ASCIIDataLoader
from utils import compute_core_metrics, FocalLoss

# Injeta os caminhos no topo para garantir herança nos subprocessos do DataLoader
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from set_global_seed import set_global_seed, SEED_GLOBAL 

def save_debug_batches(loader, output_dir, class_names, num_batches=3):
    print(f"\n📸 [DEBUG AUGS] Gerando visualização dos primeiros {num_batches} batches de treino...")
    
    # Define as constantes do ImageNet para a desnormalização gráfica
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    for batch_idx, (images, labels) in enumerate(loader):
        if batch_idx >= num_batches:
            break
            
        num_images = min(images.size(0), 16) 
        ncols = 4
        nrows = (num_images + ncols - 1) // ncols
        
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3 * nrows))
        axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]
        
        for i in range(len(axes)):
            ax = axes[i]
            if i < num_images:
                # 1. Clona o tensor para não contaminar o lote real que vai para a GPU
                img_tensor = images[i].clone().detach().cpu()
                
                # 2. DESNORMALIZAÇÃO: Aplica a matemática reversa apenas se a imagem tiver 3 canais (RGB)
                if img_tensor.size(0) == 3:
                    img_tensor = (img_tensor * std) + mean
                
                # 3. Transpõe para o formato (H, W, C) do Matplotlib
                np_img = img_tensor.permute(1, 2, 0).numpy()
                np_img = np.clip(np_img, 0, 1)
                
                # 4. Renderização em tela
                if np_img.shape[-1] == 1:
                    ax.imshow(np_img.squeeze(-1), cmap='gray')
                else:
                    ax.imshow(np_img)
                    
                true_label = class_names[labels[i].item()]
                ax.set_title(f"Img {i} | Classe: {true_label}", fontsize=9, color="blue", weight="bold")
            ax.axis('off')
            
        plt.tight_layout()
        batch_img_path = os.path.join(output_dir, f"train_batch_{batch_idx}.png")
        plt.savefig(batch_img_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"   └── 🖼️ Lote de debug salvo com sucesso em: {batch_img_path}")
    print("🟩 [DEBUG AUGS] Batches salvos. Inicializando motores de treinamento...\n")
    

def configure_backbone_freezing(model, unfreeze_groups):
    if unfreeze_groups == -1:
        print("\n🔓 [FULL TUNING] unfreeze_layers=-1 detectado. Descongelando 100% da rede para treino completo.")
        for param in model.parameters():
            param.requires_grad = True
        return

    for param in model.parameters():
        param.requires_grad = False
        
    if hasattr(model, "layer4"):
        backbone_blocks = [model.layer4, model.layer3, model.layer2, model.layer1]
        for i in range(min(unfreeze_groups, len(backbone_blocks))):
            for param in backbone_blocks[i].parameters():
                param.requires_grad = True
        for param in model.fc.parameters():
            param.requires_grad = True

    elif hasattr(model, "features") and hasattr(model, "classifier"):
        num_blocks = len(model.features)
        for i in range(min(unfreeze_groups, num_blocks)):
            idx = -(i + 1)
            for param in model.features[idx].parameters():
                param.requires_grad = True
        for param in model.classifier.parameters():
            param.requires_grad = True
    else:
        for param in model.parameters():
            param.requires_grad = True

def train(model, loader, criterion, optimizer, device, epoch, writer):
    model.train()
    running_loss = 0.0
    total_samples = 0
    
    print(f"\n--- Época {epoch} ---")
    pbar = tqdm(enumerate(loader), total=len(loader), desc=f"Treinando Ep {epoch}", leave=False)
    
    for batch_idx, (images, labels) in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        
        with autocast(device_type='cuda', dtype=torch.bfloat16):
            outputs = model(images)
            loss = criterion(outputs, labels)
            
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        total_samples += images.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        
    epoch_loss = running_loss / total_samples
    print(f"[Treino] Loss: {epoch_loss:.4f}")
    writer.add_scalar("Loss/Train", epoch_loss, epoch)
    return epoch_loss

def validate(model, loader, criterion, device, epoch, writer, num_classes, class_names):
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_targets = []
    all_predictions = []
    
    viz_class_0 = {'images': [], 'targets': [], 'preds': [], 'confs': []}
    viz_class_1 = {'images': [], 'targets': [], 'preds': [], 'confs': []}
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            
            with autocast(device_type='cuda', dtype=torch.bfloat16):
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            total_samples += images.size(0)
            
            probabilities = torch.softmax(outputs, dim=1)
            confidences, predicted = probabilities.max(1)
            
            all_targets.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            
            for i in range(images.size(0)):
                true_label = labels[i].item()
                if true_label == 0 and len(viz_class_0['images']) < 5:
                    viz_class_0['images'].append(images[i].cpu())
                    viz_class_0['targets'].append(true_label)
                    viz_class_0['preds'].append(predicted[i].item())
                    viz_class_0['confs'].append(confidences[i].item())
                elif true_label == 1 and len(viz_class_1['images']) < 5:
                    viz_class_1['images'].append(images[i].cpu())
                    viz_class_1['targets'].append(true_label)
                    viz_class_1['preds'].append(predicted[i].item())
                    viz_class_1['confs'].append(confidences[i].item())
            
    val_loss = running_loss / total_samples
    res = compute_core_metrics(y_true=all_targets, y_pred=all_predictions)
    f1_macro = res["f1_macro"]

    print(f"[Val] Loss: {val_loss:.4f} | Acc: {res['accuracy']*100:.2f}% | F1-Macro: {f1_macro:.4f} | Recall C1: {res['nsfw_recall']:.4f}")
    
    writer.add_scalar("Loss/Validation", val_loss, epoch)
    writer.add_scalar("Metrics/Accuracy", res["accuracy"], epoch)
    writer.add_scalar("Metrics/F1-Macro", f1_macro, epoch)
    
    writer.add_scalar("Metrics/Precision_Class_0", res["sfw_precision"], epoch)
    writer.add_scalar("Metrics/Precision_Class_1", res["nsfw_precision"], epoch)
    writer.add_scalar("Metrics/Recall_Class_0", res["sfw_recall"], epoch)
    writer.add_scalar("Metrics/Recall_Class_1", res["nsfw_recall"], epoch)
    
    if len(viz_class_0['images']) > 0 or len(viz_class_1['images']) > 0:
        fig, axes = plt.subplots(2, 5, figsize=(16, 7))
        def populate_row(row_idx, data_dict, class_title):
            for col_idx in range(5):
                ax = axes[row_idx, col_idx]
                if col_idx < len(data_dict['images']):
                    img_tensor = data_dict['images'][col_idx]
                    np_img = img_tensor.permute(1, 2, 0).numpy()
                    np_img = np.clip(np_img, 0, 1)
                    ax.imshow(np_img)
                    pred_lbl = class_names[data_dict['preds'][col_idx]]
                    true_lbl = class_names[data_dict['targets'][col_idx]]
                    conf_val = data_dict['confs'][col_idx] * 100
                    title_text = f"[{class_title} - {col_idx+1}]\nPred: {pred_lbl} ({conf_val:.1f}%)\nTrue: {true_lbl}"
                    text_color = "green" if data_dict['preds'][col_idx] == data_dict['targets'][col_idx] else "red"
                    ax.set_title(title_text, color=text_color, fontsize=9)
                else:
                    ax.text(0.5, 0.5, f'Sem amostra\n{class_title}', ha='center', va='center', fontsize=10, color='gray')
                ax.axis('off')

        populate_row(0, viz_class_0, class_names[0])
        populate_row(1, viz_class_1, class_names[1])
        plt.tight_layout()
        writer.add_figure("Validation/Balanced_Predictions_Grid", fig, epoch)
        plt.close(fig)
        
    return val_loss, f1_macro

def plot_loss_curves(train_history, val_history, output_dir, loss_type):
    if len(train_history) == 0: return
    plt.figure(figsize=(8, 6))
    epochs = range(1, len(train_history) + 1)
    plt.plot(epochs, train_history, label='Train Loss', color='blue', linewidth=2)
    plt.plot(epochs, val_history, label='Val Loss', color='orange', linewidth=2, linestyle='--')
    plt.title(f'Histórico de Perda ({loss_type.upper()})', fontsize=12, weight='bold')
    plt.xlabel('Época', fontsize=11)
    plt.ylabel('Valor da Loss', fontsize=11)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_history_curves.png"), dpi=150)
    plt.close()

def run_training(dataset_path='../../dataset_resnet', model_name='resnet50', 
                 epochs=100, warmup_epochs=5, batch_size=32, lr=1e-4, 
                 weight_decay=5e-2, patience=40, unfreeze_layers=2, 
                 label_smoothing=0.0, dynamic_jitter=0.15, 
                 translate=0.1, scale=0.15, p_erase=0.2, 
                 hflip_p=0.5, vflip_p=0.5, rotate_p=0.50, crop_p=(0.5, 0.20),
                 loss_type="focal", alpha_focal=0.80, gamma_focal=2.0,
                 fixed_resolution=None, p_levels=0.30, p_exposure=0.30):

    hyperparameters = {
        "dataset_path": dataset_path,
        "model_name": model_name,
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "patience": patience,
        "unfreeze_layers": unfreeze_layers,
        "label_smoothing": label_smoothing,
        "dynamic_jitter": dynamic_jitter,
        "translate": translate,
        "scale": scale,
        "p_erase": p_erase,
        "hflip_p": hflip_p,
        "vflip_p": vflip_p,
        "rotate_p": rotate_p,
        "crop_p": crop_p,
        "p_levels": p_levels,
        "loss_type": loss_type,
        "alpha_focal": alpha_focal,
        "gamma_focal": gamma_focal,
        "fixed_resolution": fixed_resolution,
        "p_exposure": p_exposure,
        "seed": SEED_GLOBAL
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    set_global_seed()

    factory = ASCIIDataLoader(
        data_dir=dataset_path, batch_size=batch_size, num_workers=4, 
        dynamic_jitter=dynamic_jitter, translate=translate, scale=scale, p_erase=p_erase,
        hflip_p=hflip_p, vflip_p=vflip_p, rotate_p=rotate_p, crop_p=crop_p,
        fixed_resolution=fixed_resolution,
        p_levels=p_levels,
        p_exposure=p_exposure
    )
    
    train_loader, train_classes = factory.get_loader('train')
    val_loader, _ = factory.get_loader('val')
    num_classes = len(train_classes)
    class_weights = factory.get_class_weights('train').to(device)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pos_fix = f"unfreeze{unfreeze_layers}_bs{batch_size}_lr{lr}_loss_{loss_type}"
    if loss_type == "focal":
        pos_fix += f"_a{alpha_focal}_g{gamma_focal}"
    if label_smoothing != 0:
        pos_fix += f"_lbSmooth{label_smoothing}"

    p_crop = crop_p[0] if isinstance(crop_p, (tuple, list)) else crop_p

    experiment_dir = f"runs/{model_name}/run_{timestamp}_{pos_fix}"
    os.makedirs(experiment_dir, exist_ok=True)
    checkpoint_path = os.path.join(experiment_dir, f"best_model_{model_name}.pth")

    json_path = os.path.join(experiment_dir, "train_hyperparameters.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(hyperparameters, f, indent=4, ensure_ascii=False)
    print(f"🟩 [CONFIG] Dicionário completo de hiperparâmetros e augs salvo em: {json_path}")

    save_debug_batches(loader=train_loader, output_dir=experiment_dir, class_names=train_classes, num_batches=3)

    model = models.get_model(model_name, weights="DEFAULT")
    
    if hasattr(model, "fc"):
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)
    elif hasattr(model, "classifier"):
        num_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(num_features, num_classes)
    else:
        raise NotImplementedError(f"A topologia de classificação do modelo '{model_name}' não é suportada.")

    configure_backbone_freezing(model, unfreeze_groups=unfreeze_layers)
    model = model.to(device)

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
    
    if loss_type == "focal":
        criterion = FocalLoss(alpha=alpha_focal, gamma=gamma_focal, label_smoothing=label_smoothing)
        print(f"📊 [LOSS] FOCAL LOSS ATIVADA | Alpha: {alpha_focal} | Gamma: {gamma_focal}")
    elif loss_type == "weighted_ce":
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
        print("📊 [LOSS] WEIGHTED CROSS-ENTROPY ATIVADA (Pesos por raiz quadrada)")
    elif loss_type == "ce":
        criterion = nn.CrossEntropyLoss(weight=None, label_smoothing=label_smoothing)
        print("📊 [LOSS] CROSS-ENTROPY PURA ATIVADA")
    
    warmup_scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
    ax_patience = ceil(patience/2)
    plateau_scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=ax_patience)

    writer = SummaryWriter(log_dir=experiment_dir)
    patience_counter = 0
    best_f1_macro = -1.0
    train_losses_history, val_losses_history, val_f1_history = [], [], []

    for epoch in range(1, epochs + 1):
        writer.add_scalar("Learning_Rate", optimizer.param_groups[0]['lr'], epoch)
        train_loss = train(model, train_loader, criterion, optimizer, device, epoch, writer)
        val_loss, val_f1 = validate(model, val_loader, criterion, device, epoch, writer, num_classes, train_classes)
        
        train_losses_history.append(train_loss)
        val_losses_history.append(val_loss)
        val_f1_history.append(val_f1)
        
        if epoch <= warmup_epochs:
            warmup_scheduler.step()
        else:
            plateau_scheduler.step(val_f1)
        
        if val_f1 > best_f1_macro:
            best_f1_macro = val_f1
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"   -> 🔥 [RECORDISTA] Novo pico de F1-Macro registrado ({val_f1:.4f})")
        else:
            patience_counter += 1
            print(f"   -> Sem melhora no F1-Macro por {patience_counter}/{patience} épocas.")
            if patience_counter >= patience:
                print(f"   🛑 Early Stopping acionado.")
                break

    plot_loss_curves(train_losses_history, val_losses_history, experiment_dir, loss_type)

    # Salva histórico de métricas por época para comparação entre modelos
    pd.DataFrame({
        "epoch": list(range(1, len(val_f1_history) + 1)),
        "val_f1_macro": val_f1_history,
        "train_loss": train_losses_history,
        "val_loss": val_losses_history,
    }).to_csv(os.path.join(experiment_dir, "train_logs.csv"), index=False)

    writer.close()
    
    return experiment_dir

if __name__ == "__main__":
    run_training(loss_type="focal", alpha_focal=0.25, gamma_focal=2.0)