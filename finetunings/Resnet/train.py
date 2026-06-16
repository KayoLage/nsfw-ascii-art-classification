import os
from math import ceil
import random
import json
import time
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import torchvision.models as models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd

# Importando a API nativa de Precisão Mista
from torch.amp import autocast

# Importando o loader customizado adaptável
from data_loader import ASCIIDataLoader

# Forçar reproducibilidade estrita em ambas as frentes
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
    for param in model.parameters():
        param.requires_grad = False
        
    backbone_blocks = [model.layer4, model.layer3, model.layer2, model.layer1]
    
    for i in range(min(unfreeze_groups, len(backbone_blocks))):
        for param in backbone_blocks[i].parameters():
            param.requires_grad = True
            
    for param in model.fc.parameters():
        print(f"🔧 Descongelando camada classificadora linear (fc).")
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


def validate(model, loader, criterion, device, epoch, writer, num_classes, class_names, strategy_name):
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
    acc = accuracy_score(all_targets, all_predictions)
    f1_macro = f1_score(all_targets, all_predictions, average='macro', zero_division=0)
    
    prec_per_class = precision_score(all_targets, all_predictions, average=None, zero_division=0)
    rec_per_class = recall_score(all_targets, all_predictions, average=None, zero_division=0)

    print(f"[{strategy_name} - Val] Loss: {val_loss:.4f} | Acc (th=0.5): {acc*100:.2f}% | F1-Macro (th=0.5): {f1_macro:.4f}")
    
    writer.add_scalar("Loss/Validation", val_loss, epoch)
    writer.add_scalar("Metrics/Accuracy", acc, epoch)
    writer.add_scalar("Metrics/F1-Macro", f1_macro, epoch)
    if len(prec_per_class) >= 2:
        writer.add_scalar("Metrics/Precision_Class_0", prec_per_class[0], epoch)
        writer.add_scalar("Metrics/Precision_Class_1", prec_per_class[1], epoch)
        writer.add_scalar("Metrics/Recall_Class_0", rec_per_class[0], epoch)
        writer.add_scalar("Metrics/Recall_Class_1", rec_per_class[1], epoch)
    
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
# 🔍 BUSCA DO LIMIAR IDEAL NA VALIDAÇÃO (EXCLUSIVO DA ESTRATÉGIA B)
# =========================================================================
def find_optimal_threshold(model, loader, device, output_dir):
    print("\n🔍 [Estratégia B] Buscando o limiar de decisão ideal no conjunto de VALIDAÇÃO...")
    model.eval()
    all_targets = []
    all_class_1_probs = []
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            with autocast(device_type='cuda', dtype=torch.bfloat16):
                outputs = model(images)
                probabilities = torch.softmax(outputs, dim=1)
            
            all_targets.extend(labels.numpy())
            all_class_1_probs.extend(probabilities[:, 1].cpu().numpy())
            
    all_targets = np.array(all_targets)
    all_class_1_probs = np.array(all_class_1_probs)
    
    thresholds = np.linspace(0.01, 0.99, 100)
    f1_scores_history = []
    best_threshold = 0.5
    best_f1_macro = -1.0
    
    for t in thresholds:
        preds_temp = (all_class_1_probs >= t).astype(int)
        score_temp = f1_score(all_targets, preds_temp, average='macro', zero_division=0)
        f1_scores_history.append(score_temp)
        
        if score_temp > best_f1_macro:
            best_f1_macro = score_temp
            best_threshold = t

    fig_f1, ax_f1 = plt.subplots(figsize=(7, 5))
    ax_f1.plot(thresholds, f1_scores_history, color='purple', lw=2, label='F1-Macro (Val)')
    ax_f1.axvline(best_threshold, color='red', linestyle='--', lw=1.5, label=f'Limiar Calibrado = {best_threshold:.4f}')
    ax_f1.set_xlabel('Limiar de Decisão (Threshold)', fontsize=11, weight='bold')
    ax_f1.set_ylabel('Score F1-Macro', fontsize=11, weight='bold')
    ax_f1.set_title('Calibração de Limiar no Conjunto de Validação', fontsize=12, weight='bold')
    ax_f1.legend(loc="lower center")
    ax_f1.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "f1_curve_validation.png"), dpi=150)
    plt.close(fig_f1)
    
    print(f"🎯 Limiar calibrado com sucesso na Validação: {best_threshold:.4f} (F1-Macro: {best_f1_macro:.4f})")
    return best_threshold


# =========================================================================
# AVALIAÇÃO CEGA NO TESTE COM RELATÓRIO JSON UNIFORME
# =========================================================================
def test_and_save_predictions(model, loader, device, num_classes, class_names, output_dir, target_threshold):
    model.eval()
    
    orig_num_workers = loader.num_workers
    loader.num_workers = 0
    
    all_targets = []
    all_images = []
    all_prob_class_1 = [] 
    all_original_filenames = [] 
    
    preds_dir = os.path.join(output_dir, "preds")
    os.makedirs(preds_dir, exist_ok=True)
    
    indices_sequenciais_sampler = [idx for lote in loader.batch_sampler.batches for idx in lote]
    
    print("\n" + "="*50)
    print(f"⏳ Executando Inferência no Teste com Limiar Fixo: {target_threshold:.4f}...")
    print("="*50)
    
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
                nome_real_arquivo = os.path.basename(caminho_completo_disco)
                all_original_filenames.append(nome_real_arquivo)
                
                idx_global += 1

    loader.num_workers = orig_num_workers
    all_targets = np.array(all_targets)
    all_prob_class_1 = np.array(all_prob_class_1)

    all_predictions = (all_prob_class_1 >= target_threshold).astype(int)
    all_confidences = [all_prob_class_1[idx] if p == 1 else (1.0 - all_prob_class_1[idx]) for idx, p in enumerate(all_predictions)]

    all_plot_filenames = []
    pbar_save = tqdm(range(len(all_images)), desc="Salvando Imagens Anotadas")
    
    for idx in pbar_save:
        t_idx = all_targets[idx]
        p_idx = all_predictions[idx]
        c_val = all_confidences[idx]
        nome_real_original = all_original_filenames[idx] 
        nome_puro_sem_extensao = os.path.splitext(nome_real_original)[0] 
        
        filename_plot = f"{nome_puro_sem_extensao}_pred{p_idx}_gt{t_idx}.png"
        all_plot_filenames.append(filename_plot)
        
        np_img = all_images[idx].permute(1, 2, 0).numpy()
        np_img = np.clip(np_img, 0, 1)
        
        fig, ax = plt.subplots(figsize=(5, 5), facecolor='black')
        ax.imshow(np_img)
        ax.axis('off')
        
        true_lbl = class_names[t_idx]
        pred_lbl = class_names[p_idx]
        text_color = "green" if p_idx == t_idx else "red"
        
        title_text = f"Arquivo Original: {nome_real_original}\nTrue (GT): {true_lbl} | Pred: {pred_lbl} ({c_val * 100:.1f}%)"
        ax.set_title(title_text, color=text_color, fontsize=11, weight='bold')
        
        plt.tight_layout()
        img_save_path = os.path.join(preds_dir, filename_plot)
        plt.savefig(img_save_path, facecolor=fig.get_facecolor(), edgecolor='none', dpi=120)
        plt.close(fig)

    acc = accuracy_score(all_targets, all_predictions)
    f1_macro_test = f1_score(all_targets, all_predictions, average='macro', zero_division=0)
    prec_per_class = precision_score(all_targets, all_predictions, average=None, zero_division=0)
    rec_per_class = recall_score(all_targets, all_predictions, average=None, zero_division=0)

    metrics_json_dict = {
        "model_architecture": str(MODEL_NAME),
        "total_test_samples": int(len(all_targets)),
        "optimal_threshold": float(target_threshold),
        "f1_macro_optimized": float(f1_macro_test),
        "accuracy_optimized": float(acc),
        "precision_class_0": float(prec_per_class[0]) if len(prec_per_class) >= 2 else None,
        "precision_class_1": float(prec_per_class[1]) if len(prec_per_class) >= 2 else None,
        "recall_class_0": float(rec_per_class[0]) if len(rec_per_class) >= 2 else None,
        "recall_class_1": float(rec_per_class[1]) if len(rec_per_class) >= 2 else None,
        "evaluation_timestamp": str(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    }
    json_path = os.path.join(output_dir, "test_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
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

    df_preds = pd.DataFrame({
        'nome_original_disco': all_original_filenames,
        'plot_gerado_preds': all_plot_filenames,
        'classe_real_id': all_targets,
        'classe_real_nome': [class_names[t] for t in all_targets],
        'predicao_id': all_predictions,
        'predicao_nome': [class_names[p] for p in all_predictions],
        'confianca_decidida': all_confidences,
        'probabilidade_crua_classe_1': all_prob_class_1
    })
    df_preds.to_csv(os.path.join(preds_dir, "test_predictions.csv"), index=False)


def plot_loss_curves(train_history, val_history, output_dir, strategy_title):
    if len(train_history) == 0:
        return
    plt.figure(figsize=(8, 6))
    epochs = range(1, len(train_history) + 1)
    plt.plot(epochs, train_history, label='Train Loss', color='blue', linewidth=2)
    plt.plot(epochs, val_history, label='Val Loss', color='orange', linewidth=2, linestyle='--')
    plt.title(f'Histórico de Perda ({strategy_title})', fontsize=12, weight='bold')
    plt.xlabel('Época', fontsize=11)
    plt.ylabel('Loss (CrossEntropy)', fontsize=11)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_history_curves.png"), dpi=150)
    plt.close()


# ==========================================
# ORQUESTRAÇÃO DO EXPERIMENTO GLOBAL
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Rodando no dispositivo: {device}")

    DATASET_PATH = '../../dataset_resnet' 
    LR = 1e-4
    PATIENCE = 40                     
    MAX_EPOCHS = 200  
    WARMUP_EPOCHS = 5

    P_NEGATIVE = 0.0
    P_CROP = 0.0
    MIN_SCALE_CROP = 1.0 

    pilha_de_testes = [
        ("resnet50", 1, 32),
        ("resnet50", 2, 32),
        ("resnet50", 3, 32),
    ]

    print(f"\n=======================================================")
    print(f"📋 PILHA DE TESTES DETECTADA: {len(pilha_de_testes)} arquiteturas agendadas.")
    print(f"=======================================================\n")

    global MODEL_NAME
    
    for idx_exp, (MODEL_NAME, UNFREEZED_BACKBONE_LAYERS, CURRENT_BATCH_SIZE) in enumerate(pilha_de_testes, 1):
        
        factory = ASCIIDataLoader(
            DATASET_PATH, batch_size=CURRENT_BATCH_SIZE, num_workers=4,
            p_negative=P_NEGATIVE, p_crop=P_CROP, min_scale_crop=MIN_SCALE_CROP
        )
        train_loader, train_classes = factory.get_loader('train')
        val_loader, _ = factory.get_loader('val')
        test_loader, _ = factory.get_loader('test')
        num_classes = len(train_classes)

        if hasattr(train_loader.dataset, 'targets'):
            train_targets = train_loader.dataset.targets
        elif hasattr(train_loader.dataset, 'base_dataset') and hasattr(train_loader.dataset.base_dataset, 'targets'):
            train_targets = train_loader.dataset.base_dataset.targets
        else:
            train_targets = []
            for _, labels in tqdm(train_loader, desc="Contando classes", leave=False):
                train_targets.extend(labels.numpy())

        count_c0 = sum(1 for t in train_targets if t == 0)
        count_c1 = sum(1 for t in train_targets if t == 1)
        total_train_samples = count_c0 + count_c1
        w0 = total_train_samples / (2.0 * count_c0) if count_c0 > 0 else 1.0
        w1 = total_train_samples / (2.0 * count_c1) if count_c1 > 0 else 1.0
        class_weights = torch.tensor([w0, w1], dtype=torch.float).to(device)

        EXPERIMENT_STRATEGIES = ["Strategy_A_F1_Fixed", "Strategy_B_Loss_Tuned"]

        for strategy in EXPERIMENT_STRATEGIES:
            print("\n" + "➔" * 70)
            print(f"🔬 EXP [{idx_exp}/{len(pilha_de_testes)}] | MODELO: {MODEL_NAME.upper()}")
            print(f"   ESTRATÉGIA ATIVA: {strategy.upper()} | Batch: {CURRENT_BATCH_SIZE}")
            print("➔" * 70)

            set_seed(42)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            pos_fix = f"unfreeze{UNFREEZED_BACKBONE_LAYERS}_batch{CURRENT_BATCH_SIZE}"
            experiment_dir = f"runs/{MODEL_NAME}/run_{timestamp}_{strategy}_{pos_fix}"
            os.makedirs(experiment_dir, exist_ok=True)
            checkpoint_path = os.path.join(experiment_dir, f"best_model_{MODEL_NAME}.pth")

            try:
                model = models.get_model(MODEL_NAME, weights="DEFAULT")
            except ValueError:
                print(f"❌ Erro: Modelo '{MODEL_NAME}' não reconhecido.")
                continue
            
            num_features = model.fc.in_features
            model.fc = nn.Linear(num_features, num_classes)
            configure_backbone_freezing(model, unfreeze_groups=UNFREEZED_BACKBONE_LAYERS)
            model = model.to(device)

            optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-2)
            criterion = nn.CrossEntropyLoss(weight=class_weights)
            
            # 🪐 1. Instancia o Agendador de Warmup Linear para as 5 primeiras épocas
            warmup_scheduler = optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, end_factor=1.0, total_iters=WARMUP_EPOCHS
            )
            
            # 🪐 2. Instancia o Agendador Plateau principal para a sequência do treino
            if strategy == "Strategy_A_F1_Fixed":
                plateau_scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=ceil(PATIENCE/2))
            else:
                plateau_scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=ceil(PATIENCE/2))

            writer = SummaryWriter(log_dir=experiment_dir)
            
            patience_counter = 0
            best_monitor_value = -1.0 if strategy == "Strategy_A_F1_Fixed" else float('inf')
            train_losses_history, val_losses_history = [], []

            try:
                for epoch in range(1, MAX_EPOCHS + 1):
                    current_lr = optimizer.param_groups[0]['lr']
                    writer.add_scalar("Learning_Rate", current_lr, epoch)

                    train_loss = train(model, train_loader, criterion, optimizer, device, epoch, writer)
                    val_loss, val_f1 = validate(model, val_loader, criterion, device, epoch, writer, num_classes, train_classes, strategy)
                    
                    train_losses_history.append(train_loss)
                    val_losses_history.append(val_loss)
                    
                    # =============================================================
                    # 🪐 GERENCIAMENTO SELETIVO DE SCHEDULERS (WARMUP VS PLATEAU)
                    # =============================================================
                    if epoch <= WARMUP_EPOCHS:
                        warmup_scheduler.step()
                        print(f"   -> [Warmup] Executando aquecimento linear da taxa de aprendizado ({epoch}/{WARMUP_EPOCHS})")
                    else:
                        if strategy == "Strategy_A_F1_Fixed":
                            plateau_scheduler.step(val_f1)
                        else:
                            plateau_scheduler.step(val_loss)
                    # =============================================================
                    
                    if strategy == "Strategy_A_F1_Fixed":
                        if val_f1 > best_monitor_value:
                            best_monitor_value = val_f1
                            patience_counter = 0
                            torch.save(model.state_dict(), checkpoint_path)
                            print(f"   -> [Estratégia A] Novo pico de F1-Macro registrado ({val_f1:.4f})")
                        else:
                            patience_counter += 1
                            if patience_counter >= PATIENCE:
                                print(f"   🛑 Early Stopping: {strategy} encerrada por paciência de F1.")
                                break
                    else:
                        if val_loss < best_monitor_value:
                            best_monitor_value = val_loss
                            patience_counter = 0
                            torch.save(model.state_dict(), checkpoint_path)
                            print(f"   -> [Estratégia B] Nova menor perda registrada ({val_loss:.4f})")
                        else:
                            patience_counter += 1
                            if patience_counter >= PATIENCE:
                                print(f"   🛑 Early Stopping: {strategy} encerrada por paciência de Loss.")
                                break

            except KeyboardInterrupt:
                print(f"\n⚠️ Interrupção manual detectada na {strategy}. Avançando para os artefatos...")

            plot_loss_curves(train_losses_history, val_losses_history, experiment_dir, strategy)

            if os.path.exists(checkpoint_path):
                model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            
            if strategy == "Strategy_A_F1_Fixed":
                optimal_th = 0.5  
            else:
                optimal_th = find_optimal_threshold(model, val_loader, device, experiment_dir) 
            
            test_and_save_predictions(model, test_loader, device, num_classes, train_classes, experiment_dir, target_threshold=optimal_th)
            writer.close()
            
            del model, optimizer, warmup_scheduler, plateau_scheduler, criterion
            torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("🏁 TODAS AS RUNS E ESTRATÉGIAS DA PILHA FORAM CONCLUÍDAS COM RIGOR CIENTÍFICO!")
    print("=" * 60 + "\n")