import os
from math import ceil
import random
import json
import time
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import torchvision.models as models
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd

# Importando a API nativa de Precisão Mista
from torch.amp import autocast

# Importando o loader customizado adaptável e o motor universal
from data_loader import ASCIIDataLoader
from utils import compute_core_metrics, FocalLoss

# Forçar reprodutibilidade estrita
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ==========================================
# FUNÇÃO DE CONFIGURAÇÃO DE CAMADAS (FREEZE)
# ==========================================
def configure_backbone_freezing(model, unfreeze_groups):
    # 1. Congela tudo por padrão
    for param in model.parameters():
        param.requires_grad = False
        
    backbone_names = ["layer4", "layer3", "layer2", "layer1"]
    backbone_blocks = [model.layer4, model.layer3, model.layer2, model.layer1]
    
    # 2. Descongelando os blocos do backbone solicitados
    print(f"\n🔓 [BACKBONE] Descongelando as {unfreeze_groups} últimas estruturas:")
    for i in range(min(unfreeze_groups, len(backbone_blocks))):
        print(f"   -> 🟢 Ativando gradientes para: {backbone_names[i]}")
        for param in backbone_blocks[i].parameters():
            param.requires_grad = True
            
    # 3. Descongelando o classificador
    print(f"🔧 [CLASSIFIER] Descongelando camada linear final (fc).\n")
    for param in model.fc.parameters():
        param.requires_grad = True


# ==========================================
# PIPELINE DE TREINO E VALIDAÇÃO BASE
# ==========================================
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
    
    # 🌟 CHAMADA AO MOTOR UNIVERSAL DE MÉTRICAS (Alinhado com ViT e YOLO)
    res = compute_core_metrics(y_true=all_targets, y_pred=all_predictions)
    f1_macro = res["f1_macro"]

    print(f"[Val] Loss: {val_loss:.4f} | Acc: {res['accuracy']*100:.2f}% | F1-Macro: {f1_macro:.4f}")
    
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


# =========================================================================
# AVALIAÇÃO CEGA NO TESTE COM RELATÓRIO JSON UNIFORME
# =========================================================================
def test_and_save_predictions(model, loader, device, num_classes, class_names, output_dir, model_name, loss_type, target_threshold=0.5):
    model.eval()
    orig_num_workers = loader.num_workers
    loader.num_workers = 0
    
    all_targets, all_images, all_prob_class_1, all_original_filenames = [], [], [], []
    preds_dir = os.path.join(output_dir, "preds")
    os.makedirs(preds_dir, exist_ok=True)
    
    indices_sequenciais_sampler = [idx for lote in list(loader.batch_sampler) for idx in lote]
    print(f"\n⏳ Executando Inferência Cega de Teste (Limiar: {target_threshold})...")
    
    idx_global = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with autocast(device_type='cuda', dtype=torch.bfloat16):
                outputs = model(images)
                probabilities = torch.softmax(outputs, dim=1)
            
            for i in range(images.size(0)):
                all_targets.append(labels[i].item())
                all_prob_class_1.append(probabilities[i, 1].item())
                all_images.append(images[i].cpu())
                
                idx_dataset = indices_sequenciais_sampler[idx_global]
                caminho_completo_disco = loader.dataset.base_dataset.samples[idx_dataset][0] 
                all_original_filenames.append(os.path.basename(caminho_completo_disco))
                idx_global += 1

    loader.num_workers = orig_num_workers
    all_targets = np.array(all_targets)
    all_prob_class_1 = np.array(all_prob_class_1)
    all_predictions = (all_prob_class_1 >= target_threshold).astype(int)
    all_confidences = [all_prob_class_1[idx] if p == 1 else (1.0 - all_prob_class_1[idx]) for idx, p in enumerate(all_predictions)]

    all_plot_filenames = []
    for idx in tqdm(range(len(all_images)), desc="Salvando Imagens Anotadas"):
        t_idx, p_idx, c_val = all_targets[idx], all_predictions[idx], all_confidences[idx]
        nome_real_original = all_original_filenames[idx]
        nome_puro = os.path.splitext(nome_real_original)[0]
        
        filename_plot = f"{nome_puro}_pred{p_idx}_gt{t_idx}.png"
        all_plot_filenames.append(filename_plot)
        
        np_img = all_images[idx].permute(1, 2, 0).numpy()
        np_img = np.clip(np_img, 0, 1)
        
        fig, ax = plt.subplots(figsize=(5, 5), facecolor='black')
        ax.imshow(np_img)
        ax.axis('off')
        
        text_color = "green" if p_idx == t_idx else "red"
        title_text = f"Arquivo: {nome_real_original}\nTrue: {class_names[t_idx]} | Pred: {class_names[p_idx]} ({c_val * 100:.1f}%)"
        ax.set_title(title_text, color=text_color, fontsize=10, weight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(preds_dir, filename_plot), facecolor=fig.get_facecolor(), edgecolor='none', dpi=120)
        plt.close(fig)

    # 🌟 EXTRAÇÃO UNIFORME VIA UTILS.PY PARA O JSON DE TESTE
    test_res = compute_core_metrics(y_true=all_targets, y_pred=all_predictions)

    metrics_json_dict = {
        "model_architecture": str(model_name),
        "loss_type": str(loss_type),
        "total_test_samples": int(len(all_targets)),
        "optimal_threshold": float(target_threshold),
        "f1_macro": test_res["f1_macro"],
        "accuracy": test_res["accuracy"],
        "precision_class_0": test_res["sfw_precision"],
        "precision_class_1": test_res["nsfw_precision"],
        "recall_class_0": test_res["sfw_recall"],
        "recall_class_1": test_res["nsfw_recall"]
    }
    with open(os.path.join(output_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_json_dict, f, indent=4, ensure_ascii=False)

    cm = confusion_matrix(all_targets, all_predictions)
    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    im = ax_cm.imshow(cm, cmap='Purples', interpolation='nearest')
    fig_cm.colorbar(im, ax=ax_cm)
    ax_cm.set_xticks(np.arange(num_classes))
    ax_cm.set_yticks(np.arange(num_classes))
    ax_cm.set_xticklabels(class_names)
    ax_cm.set_yticklabels(class_names)
    thresh = cm.max() / 2.0
    for i in range(num_classes):
        for j in range(num_classes):
            ax_cm.text(j, i, format(cm[i, j], 'd'), ha="center", va="center",
                       color="white" if cm[i, j] > thresh else "black", fontsize=12, weight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix_test.png"), dpi=150)
    plt.close(fig_cm)

    pd.DataFrame({
        'nome_original_disco': all_original_filenames,
        'plot_gerado_preds': all_plot_filenames,
        'classe_real_id': all_targets,
        'classe_real_nome': [class_names[t] for t in all_targets],
        'predicao_id': all_predictions,
        'predicao_nome': [class_names[p] for p in all_predictions],
        'confianca_decidida': all_confidences,
        'probabilidade_crua_classe_1': all_prob_class_1
    }).to_csv(os.path.join(preds_dir, "test_predictions.csv"), index=False)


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


# ==========================================
# FUNÇÃO CENTRAL DE ORQUESTRAÇÃO DO TRAINER
# ==========================================
def run_training(dataset_path='../../dataset_resnet', model_name='resnet50', 
                 epochs=100, warmup_epochs=5, batch_size=32, lr=1e-4, 
                 weight_decay=5e-2, patience=40, unfreeze_layers=2, 
                 label_smoothing=0.0, dynamic_jitter=0.15, p_negative=0.0, 
                 p_crop=0.0, min_scale_crop=1.0,
                 loss_type="focal", alpha_focal=0.80, gamma_focal=2.0):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42)

    # Inicialização unificada da Factory do Loader
    factory = ASCIIDataLoader(
        dataset_path, batch_size=batch_size, num_workers=4, 
        dynamic_jitter=dynamic_jitter, p_negative=p_negative, 
        p_crop=p_crop, min_scale_crop=min_scale_crop
    )
    train_loader, train_classes = factory.get_loader('train')
    val_loader, _ = factory.get_loader('val')
    test_loader, _ = factory.get_loader('test')
    num_classes = len(train_classes)
    class_weights = factory.get_class_weights('train').to(device)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pos_fix = f"unfreeze{unfreeze_layers}_bs{batch_size}_lr{lr}_loss_{loss_type}"
    if loss_type == "focal":
        pos_fix += f"_a{alpha_focal}_g{gamma_focal}"
    if label_smoothing != 0:
        pos_fix += f"_lbSmooth{label_smoothing}"
        
    experiment_dir = f"runs/{model_name}/run_{timestamp}_{pos_fix}"
    os.makedirs(experiment_dir, exist_ok=True)
    checkpoint_path = os.path.join(experiment_dir, f"best_model_{model_name}.pth")

    model = models.get_model(model_name, weights="DEFAULT")
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    configure_backbone_freezing(model, unfreeze_groups=unfreeze_layers)
    model = model.to(device)

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
    
    # 🌟 CHAVEAMENTO DINÂMICO E REAPROVEITAMENTO DA LOSS DO UTILS.PY
    if loss_type == "focal":
        criterion = FocalLoss(alpha=alpha_focal, gamma=gamma_focal, label_smoothing=label_smoothing)
        print(f"📊 [RESNET LOSS] FOCAL LOSS ATIVADA | Alpha: {alpha_focal} | Gamma: {gamma_focal}")
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
        print("📊 [RESNET LOSS] WEIGHTED CROSS-ENTROPY (RAIZ QUADRADA) ATIVADA")
    
    warmup_scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
    plateau_scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=ceil(patience/2))

    writer = SummaryWriter(log_dir=experiment_dir)
    patience_counter = 0
    best_f1_macro = -1.0
    train_losses_history, val_losses_history = [], []

    for epoch in range(1, epochs + 1):
        writer.add_scalar("Learning_Rate", optimizer.param_groups[0]['lr'], epoch)
        train_loss = train(model, train_loader, criterion, optimizer, device, epoch, writer)
        val_loss, val_f1 = validate(model, val_loader, criterion, device, epoch, writer, num_classes, train_classes)
        
        train_losses_history.append(train_loss)
        val_losses_history.append(val_loss)
        
        if epoch <= warmup_epochs:
            warmup_scheduler.step()
        else:
            plateau_scheduler.step(val_f1)
        
        # Correção limpa do Early Stopping baseado no F1-Macro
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
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        
    test_and_save_predictions(model, test_loader, device, num_classes, train_classes, experiment_dir, model_name, loss_type, target_threshold=0.5)
    writer.close()
    
    return experiment_dir