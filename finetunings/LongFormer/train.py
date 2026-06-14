# train.py
import os
import random
import warnings
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from transformers import LongformerForSequenceClassification
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from tqdm import tqdm
from data_loader import TokenDataLoader

# ==========================================
# CONFIGURAÇÃO DE SILENCIAMENTO DE AVISOS
# ==========================================
# Ignora os avisos irritantes do matplotlib/tensorboard sobre os caracteres Braille ausentes na fonte do sistema
warnings.filterwarnings("ignore", category=UserWarning, message=".*Glyph.*missing from font.*")

# Forçar reproducibilidade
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
    """
    Controla o fine-tuning do Longformer de trás para frente.
    O corpo do Longformer-Base possui 12 camadas de atenção.
    """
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
# PIPELINE DE TREINO, VALIDAÇÃO E TESTE
# ==========================================
def train(model, loader, criterion, optimizer, device, epoch, writer):
    model.train()
    running_loss = 0.0
    total_samples = 0
    
    print(f"\n--- Época {epoch} ---")
    
    # Progresso de Treino - leave=False faz a barra sumir ao terminar a época
    pbar = tqdm(loader, desc=f"[Treino] Processando Lotes", leave=False)
    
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
        
        # Atualiza a perda dinâmica na própria barra de progresso
        pbar.set_postfix({"Loss Atual": f"{loss.item():.4f}"})
        
    epoch_loss = running_loss / total_samples
    print(f"[Treino] Loss Consolida: {epoch_loss:.4f}")
    
    writer.add_scalar("Loss/Train", epoch_loss, epoch)
    return epoch_loss


def validate(model, loader, criterion, device, epoch, writer, num_classes, class_names, tokenizer):
    model.eval()
    running_loss = 0.0
    total_samples = 0
    
    all_targets = []
    all_predictions = []
    
    viz_class_0 = {'texts': [], 'targets': [], 'preds': [], 'confs': []}
    viz_class_1 = {'texts': [], 'targets': [], 'preds': [], 'confs': []}
    
    # Progresso de Validação - leave=False faz a barra desaparecer ao terminar
    pbar = tqdm(loader, desc=f"[Validação] Calculando Métricas", leave=False)
    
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
            confidences, predicted = probabilities.max(1)
            
            all_targets.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            
            for i in range(labels.size(0)):
                true_label = labels[i].item()
                
                if true_label == 0 and len(viz_class_0['texts']) < 5:
                    raw_text = tokenizer.decode(input_ids[i], skip_special_tokens=False)
                    raw_text = raw_text.replace("[SPACE]", " ").replace("[NEWLINE]", "\n")
                    raw_text = raw_text.replace("<s>", "").replace("</s>", "").replace("<pad>", "")
                    
                    viz_class_0['texts'].append(raw_text)
                    viz_class_0['targets'].append(true_label)
                    viz_class_0['preds'].append(predicted[i].item())
                    viz_class_0['confs'].append(confidences[i].item())
                    
                elif true_label == 1 and len(viz_class_1['texts']) < 5:
                    raw_text = tokenizer.decode(input_ids[i], skip_special_tokens=False)
                    raw_text = raw_text.replace("[SPACE]", " ").replace("[NEWLINE]", "\n")
                    raw_text = raw_text.replace("<s>", "").replace("</s>", "").replace("<pad>", "")
                    
                    viz_class_1['texts'].append(raw_text)
                    viz_class_1['targets'].append(true_label)
                    viz_class_1['preds'].append(predicted[i].item())
                    viz_class_1['confs'].append(confidences[i].item())
            
    val_loss = running_loss / total_samples
    acc = accuracy_score(all_targets, all_predictions)
    
    metric_avg = 'binary' if num_classes == 2 else 'macro'
    f1 = f1_score(all_targets, all_predictions, average=metric_avg, zero_division=0)
    recall = recall_score(all_targets, all_predictions, average=metric_avg, zero_division=0)
    precision = precision_score(all_targets, all_predictions, average=metric_avg, zero_division=0)

    print(f"[Validação] Loss: {val_loss:.4f} | Acc: {acc*100:.2f}% | F1: {f1:.4f}")
    
    writer.add_scalar("Loss/Validation", val_loss, epoch)
    writer.add_scalar("Metrics/Accuracy", acc, epoch)
    writer.add_scalar("Metrics/F1-Score", f1, epoch)
    writer.add_scalar("Metrics/Recall", recall, epoch)
    writer.add_scalar("Metrics/Precision", precision, epoch)
    
    if len(viz_class_0['texts']) > 0 or len(viz_class_1['texts']) > 0:
        fig, axes = plt.subplots(2, 5, figsize=(16, 7))
        
        def populate_row(row_idx, data_dict, class_title):
            for col_idx in range(5):
                ax = axes[row_idx, col_idx]
                ax.axis('off')
                
                if col_idx < len(data_dict['texts']):
                    text_snippet = data_dict['texts'][col_idx]
                    if len(text_snippet) > 250:
                        text_snippet = text_snippet[:250] + "\n...[TRUNCATED]..."
                    
                    pred_lbl = class_names[data_dict['preds'][col_idx]]
                    true_lbl = class_names[data_dict['targets'][col_idx]]
                    conf_val = data_dict['confs'][col_idx] * 100
                    
                    title_text = f"[{class_title} - {col_idx+1}]\nPred: {pred_lbl} ({conf_val:.1f}%)\nTrue: {true_lbl}"
                    text_color = "green" if data_dict['preds'][col_idx] == data_dict['targets'][col_idx] else "red"
                    
                    ax.set_title(title_text, color=text_color, fontsize=9, weight='bold')
                    ax.text(0.01, 0.95, text_snippet, family='monospace', fontsize=5.5, 
                            va='top', ha='left', transform=ax.transAxes,
                            bbox=dict(boxstyle='round', facecolor='whitesmoke', alpha=0.5, edgecolor='lightgray'))
                else:
                    ax.text(0.5, 0.5, f'Sem amostra\n{class_title}', ha='center', va='center', fontsize=10, color='gray')

        populate_row(0, viz_class_0, class_names[0])
        populate_row(1, viz_class_1, class_names[1])
        
        plt.tight_layout()
        writer.add_figure("Validation/Balanced_Predictions_Grid", fig, epoch)
        plt.close(fig)
    
    return val_loss, acc


def test(model, loader, device, num_classes):
    print("\n" + "="*40 + "\nIniciando Avaliação no Dataset de TESTE...")
    model.eval()
    
    all_targets = []
    all_predictions = []
    
    pbar = tqdm(loader, desc="[Teste] Processando", leave=False)
    
    with torch.no_grad():
        for batch_inputs, labels in pbar:
            input_ids = batch_inputs["input_ids"].to(device)
            attention_mask = batch_inputs["attention_mask"].to(device)
            labels = labels.to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            _, predicted = logits.max(1)
            
            all_targets.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            
    acc = accuracy_score(all_targets, all_predictions)
    metric_avg = 'binary' if num_classes == 2 else 'macro'
    
    f1 = f1_score(all_targets, all_predictions, average=metric_avg, zero_division=0)
    recall = recall_score(all_targets, all_predictions, average=metric_avg, zero_division=0)
    precision = precision_score(all_targets, all_predictions, average=metric_avg, zero_division=0)

    print("-"*40)
    print(f"Métricas de Teste Finais (Estratégia: {metric_avg}):")
    print(f"Acurácia : {acc*100:.2f}%")
    print(f"F1-Score : {f1:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"Precision: {precision:.4f}")
    print("="*40)


# ==========================================
# CONFIGURAÇÃO DE DIRETÓRIOS E HIPERPARÂMETROS
# ==========================================
if __name__ == "__main__":
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Rodando no dispositivo: {device}")

    MODEL_NAME = "longformer-base"
    HF_PATH = "allenai/longformer-base-4046" if "allenai" in locals() else "allenai/longformer-base-4096"
    BATCH_SIZE = 48                  
    DATASET_PATH = '../../dataset_txt'
    LR = 2e-5                       
    PATIENCE = 5                    
    MAX_EPOCHS = 50
    MAX_SEQUENCE_LENGTH = 4096 
    
    UNFREEZE_BACKBONE_LAYERS = 1    

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pos_fix_hyperparameters = f"bs{BATCH_SIZE}_lr{LR}_unfreeze{UNFREEZE_BACKBONE_LAYERS}"
    experiment_dir = f"runs/run_{timestamp}_{pos_fix_hyperparameters}"
    
    os.makedirs(experiment_dir, exist_ok=True)
    checkpoint_path = os.path.join(experiment_dir, f"best_model_{MODEL_NAME}.pth")
    
    print(f"Resultados e checkpoints serão salvos em: {experiment_dir}")

    # 1. Inicializando os DataLoaders
    loader = TokenDataLoader(
        DATASET_PATH, 
        batch_size=BATCH_SIZE, 
        num_workers=4, 
        max_length=MAX_SEQUENCE_LENGTH
    )
    train_loader, train_classes = loader.get_loader('train')
    val_loader, _ = loader.get_loader('val')
    test_loader, _ = loader.get_loader('test')
    
    native_tokenizer = loader.collate_fn.tokenizer
    num_classes = len(train_classes)
    print(f"Dataset carregado dinamicamente com {num_classes} classes: {train_classes}")

    # 2. Carregando o modelo Sequence Classification dedicado do Longformer
    print(f"Instanciando o modelo {HF_PATH} com pesos pré-treinados...")
    model = LongformerForSequenceClassification.from_pretrained(HF_PATH, num_labels=num_classes)
    
    model.resize_token_embeddings(len(native_tokenizer))
    configure_encoder_freezing(model, unfreeze_layers=UNFREEZE_BACKBONE_LAYERS)
    model = model.to(device)

    # 3. Otimizador, Loss e Scheduler
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)

    # 4. Inicializando TensorBoard
    writer = SummaryWriter(log_dir=experiment_dir)

    best_val_loss = float('inf')
    patience_counter = 0

    # 5. Loop Principal
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train(model, train_loader, criterion, optimizer, device, epoch, writer)
        val_loss, val_acc = validate(
            model, val_loader, criterion, device, epoch, writer, 
            num_classes, class_names=train_classes, tokenizer=native_tokenizer
        )
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"-> Checkpoint salvo: Nova menor perda de validação ({val_loss:.4f})")
        else:
            patience_counter += 1
            print(f"-> Sem melhora na validação por {patience_counter}/{PATIENCE} épocas.")
            
        if patience_counter >= PATIENCE:
            print(f"\n[Early Stopping] Treinamento interrompido na época {epoch}. O modelo estagnou.")
            break

    # 6. Avaliação Final no Dataset de Teste
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
    
    test(model, test_loader, device, num_classes)
    writer.close()