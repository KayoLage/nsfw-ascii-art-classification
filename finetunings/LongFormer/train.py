import os
import json
import random
import time
import warnings
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from transformers import LongformerForSequenceClassification
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm
from data_loader import TokenDataLoader

# ==========================================
# CONFIGURAÇÃO DE SILENCIAMENTO DE AVISOS
# ==========================================
warnings.filterwarnings("ignore", category=UserWarning, message=".*Glyph.*missing from font.*")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ==========================================
# FUNÇÃO DE CONFIGURAÇÃO DE CAMADAS (FREEZE)
# ==========================================
def configure_encoder_freezing(model, unfreeze_layers):
    for param in model.longformer.parameters():
        param.requires_grad = False
    encoder_layers = model.longformer.encoder.layer
    num_layers = len(encoder_layers)
    for i in range(min(unfreeze_layers, num_layers)):
        layer_idx = -(i + 1)
        for param in encoder_layers[layer_idx].parameters():
            param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True


# ==========================================
# PIPELINE DE TREINO E VALIDAÇÃO
# ==========================================
def train(model, loader, criterion, optimizer, device, epoch, writer):
    model.train()
    running_loss = 0.0
    total_samples = 0
    
    pbar = tqdm(loader, desc=f"[Treino] Lotes", leave=False)
    for batch_inputs, labels in pbar:
        input_ids = batch_inputs["input_ids"].to(device)
        attention_mask = batch_inputs["attention_mask"].to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)
        pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
        
    epoch_loss = running_loss / total_samples
    print(f"[Treino] Loss Consolidada: {epoch_loss:.4f}")
    writer.add_scalar("Loss/Train", epoch_loss, epoch)
    return epoch_loss


def validate(model, loader, criterion, device, epoch, writer):
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_targets = []
    all_predictions = []
    
    pbar = tqdm(loader, desc=f"[Validação] Calculando", leave=False)
    with torch.no_grad():
        for batch_inputs, labels in pbar:
            input_ids = batch_inputs["input_ids"].to(device)
            attention_mask = batch_inputs["attention_mask"].to(device)
            labels = labels.to(device)
            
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
    acc = accuracy_score(all_targets, all_predictions)
    f1 = f1_score(all_targets, all_predictions, average='macro', zero_division=0)
    recall = recall_score(all_targets, all_predictions, average='macro', zero_division=0)
    precision = precision_score(all_targets, all_predictions, average='macro', zero_division=0)

    print(f"[Val] Loss: {val_loss:.4f} | Acc (th=0.5): {acc*100:.2f}% | F1 Macro (th=0.5): {f1:.4f}")
    
    writer.add_scalar("Loss/Validation", val_loss, epoch)
    writer.add_scalar("Metrics/Accuracy_th0.5", acc, epoch)
    writer.add_scalar("Metrics/F1-Score_Macro_th0.5", f1, epoch)
    writer.add_scalar("Metrics/Recall_Macro_th0.5", recall, epoch)
    writer.add_scalar("Metrics/Precision_Macro_th0.5", precision, epoch)
    
    return val_loss, f1


# ==========================================
# AVALIAÇÃO CEGA NO TESTE (FIXADO TH=0.5)
# ==========================================
def test(model, loader, device, experiment_dir, threshold=0.5):
    print(f"\n" + "="*40 + f"\nIniciando Avaliação no Dataset de TESTE (Limiar Fixo: {threshold:.4f})...")
    model.eval()
    all_targets = []
    all_class_1_probs = []
    
    pbar = tqdm(loader, desc="[Teste] Processando", leave=False)
    with torch.no_grad():
        for batch_inputs, labels in pbar:
            input_ids = batch_inputs["input_ids"].to(device)
            attention_mask = batch_inputs["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probabilities = torch.softmax(outputs.logits, dim=1)
            
            all_targets.extend(labels.cpu().numpy())
            all_class_1_probs.extend(probabilities[:, 1].cpu().numpy())
            
    all_targets = np.array(all_targets)
    all_class_1_probs = np.array(all_class_1_probs)
    
    final_preds = (all_class_1_probs >= threshold).astype(int)
    final_acc = accuracy_score(all_targets, final_preds)
    f1_macro = f1_score(all_targets, final_preds, average='macro', zero_division=0)
    
    precision_per_class = precision_score(all_targets, final_preds, average=None, zero_division=0)
    recall_per_class = recall_score(all_targets, final_preds, average=None, zero_division=0)
    
    test_metrics_report = {
        "total_test_samples": int(len(all_targets)),
        "optimal_threshold": float(threshold),
        "f1_macro_optimized": float(f1_macro),
        "accuracy_optimized": float(final_acc),
        "precision_class_0": float(precision_per_class[0]),
        "precision_class_1": float(precision_per_class[1]),
        "recall_class_0": float(recall_per_class[0]),
        "recall_class_1": float(recall_per_class[1])
    }
    
    report_json_path = os.path.join(experiment_dir, "test_metrics.json")
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics_report, f, indent=4)

    # Matriz de Confusão
    cm = confusion_matrix(all_targets, final_preds)
    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    im = ax_cm.imshow(cm, cmap='Blues', interpolation='nearest')
    fig_cm.colorbar(im, ax=ax_cm)
    
    class_names = ["Classe 0", "Classe 1"]
    ax_cm.set_xticks(np.arange(2))
    ax_cm.set_yticks(np.arange(2))
    ax_cm.set_xticklabels(class_names)
    ax_cm.set_yticklabels(class_names)
    
    ax_cm.set_xlabel('Predito (Predicted)', fontsize=11, weight='bold')
    ax_cm.set_ylabel('Verdadeiro (Ground Truth)', fontsize=11, weight='bold')
    ax_cm.set_title(f'Matriz de Confusão\n(Threshold: {threshold:.4f})', fontsize=12, weight='bold')
    
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i, format(cm[i, j], 'd'), ha="center", va="center",
                       color="white" if cm[i, j] > thresh else "black", fontsize=12, weight='bold')
            
    plt.tight_layout()
    cm_path = os.path.join(experiment_dir, "confusion_matrix_test.png")
    plt.savefig(cm_path, dpi=300)
    plt.close(fig_cm)

    print("-"*40)
    print(f"🎯 Resultados de Teste Gravados:")
    print(f"Acurácia Global              : {final_acc*100:.2f}%")
    print(f"F1-Score Macro               : {f1_macro:.4f}")
    print(f"Classe 0 -> Precision: {precision_per_class[0]:.4f} | Recall: {recall_per_class[0]:.4f}")
    print(f"Classe 1 -> Precision: {precision_per_class[1]:.4f} | Recall: {recall_per_class[1]:.4f}")
    print("-" * 40)
    print(f"💾 Relatório JSON salvo em: {report_json_path}")
    print(f"🖼️  Matriz de Confusão salva em: {cm_path}")
    print("="*40)


# ==========================================
# ORQUESTRADOR GLOBAL DO EXPERIMENTO
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Rodando no dispositivo: {device}")

    # Forçar semente global antes do início do fluxo
    set_seed(42)

    MODEL_NAME = "longformer-base"
    HF_PATH = "allenai/longformer-base-4096"
    BATCH_SIZE = 16                  
    DATASET_PATH = '../../dataset_txt'
    LR = 2e-5                       
    PATIENCE = 5                    
    MAX_EPOCHS = 50
    MAX_SEQUENCE_LENGTH = 4096 
    UNFREEZE_BACKBONE_LAYERS = 1    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Configuração de diretórios e logs unificados
    pos_fix = f"bs{BATCH_SIZE}_lr{LR}_unfreeze{UNFREEZE_BACKBONE_LAYERS}"
    experiment_dir = f"runs/run_{timestamp}_F1_Macro_Optimized_{pos_fix}"
    os.makedirs(experiment_dir, exist_ok=True)
    checkpoint_path = os.path.join(experiment_dir, f"best_model_{MODEL_NAME}.pth")

    # Carrega os DataLoaders
    loader = TokenDataLoader(DATASET_PATH, batch_size=BATCH_SIZE, num_workers=4, max_length=MAX_SEQUENCE_LENGTH)
    train_loader, train_classes = loader.get_loader('train')
    val_loader, _ = loader.get_loader('val')
    test_loader, _ = loader.get_loader('test')
    native_tokenizer = loader.collate_fn.tokenizer
    num_classes = len(train_classes)

    # Cálculo dos Pesos Inversos da Frequência para tratar o desbalanceamento 1:5
    if hasattr(train_loader.dataset, 'labels'): train_labels = np.array(train_loader.dataset.labels)
    elif hasattr(train_loader.dataset, 'targets'): train_labels = np.array(train_loader.dataset.targets)
    else: train_labels = np.array([label for _, label in train_loader.dataset])
        
    count_class_0, count_class_1 = np.sum(train_labels == 0), np.sum(train_labels == 1)
    weight_0 = len(train_labels) / (num_classes * count_class_0)
    weight_1 = len(train_labels) / (num_classes * count_class_1)
    class_weights = torch.tensor([weight_0, weight_1], dtype=torch.float, device=device)

    # Alocação limpa do modelo
    model = LongformerForSequenceClassification.from_pretrained(HF_PATH, num_labels=num_classes)
    model.resize_token_embeddings(len(native_tokenizer))
    configure_encoder_freezing(model, unfreeze_layers=UNFREEZE_BACKBONE_LAYERS)
    model = model.to(device)

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=2) # scheduler agora monitora o F1 (modo max)
    writer = SummaryWriter(log_dir=experiment_dir)

    # Variáveis de monitoramento focadas puramente em F1-Macro
    patience_counter = 0
    best_f1_macro = 0.0
    history_epochs, history_train_loss, history_val_loss, history_val_f1 = [], [], [], []

    print(f"\n" + "#"*80)
    print(f"🚀 PIPELINE EXCLUSIVO ATIVADO: FOCO EM F1-MACRO (TH=0.5)")
    print("#"*80)

    try:
        for epoch in range(1, MAX_EPOCHS + 1):
            start_time = time.time()
            
            train_loss = train(model, train_loader, criterion, optimizer, device, epoch, writer)
            val_loss, val_f1 = validate(model, val_loader, criterion, device, epoch, writer)
            
            epoch_duration = time.time() - start_time
            mins, secs = divmod(epoch_duration, 60)
            print(f"⏱  Tempo da Época {epoch}: {int(mins)}m {int(secs)}s")
            writer.add_scalar("Time/Epoch_Duration", epoch_duration, epoch)
            
            history_epochs.append(epoch)
            history_train_loss.append(train_loss)
            history_val_loss.append(val_loss)
            history_val_f1.append(val_f1)
            
            # Altera o scheduler para reduzir o LR se o F1-Macro parar de subir
            scheduler.step(val_f1)
            
            # =============================================================
            # CHECKPOINT BASEADO EXCLUSIVAMENTE NO MAIOR F1-MACRO DA VALIDAÇÃO
            # =============================================================
            if val_f1 > best_f1_macro:
                best_f1_macro = val_f1
                patience_counter = 0
                torch.save(model.state_dict(), checkpoint_path)
                print(f"-> 🔥 [RECORDISTA] Checkpoint salvo: Novo maior F1 Macro ({val_f1:.4f})")
            else:
                patience_counter += 1
                print(f"-> Sem melhora no F1-Macro por {patience_counter}/{PATIENCE} épocas.")

            if patience_counter >= PATIENCE:
                print(f"\n[Early Stopping] Treinamento interrompido na época {epoch}.")
                break

    except KeyboardInterrupt:
        print(f"\n🛑 Execução interrompida via Ctrl+C pelo usuário! Gerando gráficos com dados atuais...")

    # Geração das curvas de histórico locais
    if len(history_epochs) > 0:
        plt.figure(figsize=(9, 5))
        plt.plot(history_epochs, history_train_loss, label="Loss Treino", color="#1f77b4", marker='o')
        plt.plot(history_epochs, history_val_loss, label="Loss Validação", color="#d62728", marker='s')
        plt.title("Evolução da Perda (Loss)", fontweight='bold')
        plt.grid(True, linestyle="--", alpha=0.6); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(experiment_dir, "loss_curve.png"), dpi=300); plt.close()

        plt.figure(figsize=(9, 5))
        plt.plot(history_epochs, history_val_f1, label="F1-Score Macro (Val, th=0.5)", color="#2ca02c", marker='^')
        plt.title("Evolução do F1-Score Macro", fontweight='bold')
        plt.grid(True, linestyle="--", alpha=0.6); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(experiment_dir, "f1_macro_curve.png"), dpi=300); plt.close()

    # Recupera o melhor modelo com maior F1-Macro antes do teste cego
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    # Execução do teste definitivo com limiar clássico de 0.5
    test(model, test_loader, device, experiment_dir, threshold=0.5)
    writer.close()
    
    del model, optimizer, scheduler, criterion
    torch.cuda.empty_cache()

    print("\n" + "="*80)
    print(" 🎉 EXPERIMENTO CONCLUÍDO COM SUCESSO! ARTEFATOS GRAVADOS EM DISCO. 🎉")
    print("="*80)