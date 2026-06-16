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
# 📑 Adicionado confusion_matrix nos imports do sklearn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm
from data_loader import TokenDataLoader

# ==========================================
# CONFIGURAÇÃO DE SILENCIAMENTO DE AVISOS
# ==========================================
warnings.filterwarnings("ignore", category=UserWarning, message=".*Glyph.*missing from font.*")

# Forçar reproducibilidade estrita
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
# PIPELINE DE TREINO E VALIDAÇÃO BASE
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


def validate(model, loader, criterion, device, epoch, writer, tokenizer, strategy_name):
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

    print(f"[{strategy_name} - Val] Loss: {val_loss:.4f} | Acc (th=0.5): {acc*100:.2f}% | F1 Macro (th=0.5): {f1:.4f}")
    
    writer.add_scalar("Loss/Validation", val_loss, epoch)
    writer.add_scalar("Metrics/Accuracy_th0.5", acc, epoch)
    writer.add_scalar("Metrics/F1-Score_Macro_th0.5", f1, epoch)
    writer.add_scalar("Metrics/Recall_Macro_th0.5", recall, epoch)
    writer.add_scalar("Metrics/Precision_Macro_th0.5", precision, epoch)
    
    return val_loss, f1


# =========================================================================
# 🔍 BUSCA DO LIMIAR IDEAL NA VALIDAÇÃO (EXCLUSIVO DA ESTRATÉGIA B)
# =========================================================================
def find_optimal_threshold(model, loader, device):
    print("\n🔍 [Estratégia B] Buscando o limiar ideal no conjunto de VALIDAÇÃO...")
    model.eval()
    all_targets = []
    all_class_1_probs = []
    
    with torch.no_grad():
        for batch_inputs, labels in loader:
            input_ids = batch_inputs["input_ids"].to(device)
            attention_mask = batch_inputs["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=1)
            
            all_targets.extend(labels.numpy())
            all_class_1_probs.extend(probs[:, 1].cpu().numpy())
            
    all_targets = np.array(all_targets)
    all_class_1_probs = np.array(all_class_1_probs)
    
    best_threshold = 0.5
    best_f1_macro = 0.0
    
    for th in np.linspace(0.01, 0.99, 100):
        preds = (all_class_1_probs >= th).astype(int)
        current_f1 = f1_score(all_targets, preds, average='macro', zero_division=0)
        if current_f1 > best_f1_macro:
            best_f1_macro = current_f1
            best_threshold = th
            
    print(f"🎯 Limiar calibrado com sucesso na validação: {best_threshold:.4f} (F1 Macro: {best_f1_macro:.4f})")
    return best_threshold


# =========================================================================
# 💾 AVALIAÇÃO CEGA NO TESTE, RELATÓRIO JSON E MATRIZ DE CONFUSÃO
# =========================================================================
def test(model, loader, device, experiment_dir, optimal_threshold):
    print(f"\n" + "="*40 + f"\nIniciando Avaliação no Dataset de TESTE (Limiar Fixo: {optimal_threshold:.4f})...")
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
    
    # Executa a binarização com o limiar determinado pela respectiva estratégia
    final_preds = (all_class_1_probs >= optimal_threshold).astype(int)
    final_acc = accuracy_score(all_targets, final_preds)
    f1_macro = f1_score(all_targets, final_preds, average='macro', zero_division=0)
    
    precision_per_class = precision_score(all_targets, final_preds, average=None, zero_division=0)
    recall_per_class = recall_score(all_targets, final_preds, average=None, zero_division=0)
    
    # Dicionário estruturado idêntico para ambas as tabelas do artigo
    test_metrics_report = {
        "total_test_samples": int(len(all_targets)),
        "optimal_threshold": float(optimal_threshold),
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

    # 📊 GERAÇÃO DA MATRIZ DE CONFUSÃO LOCAL (.PNG)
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
    ax_cm.set_title(f'Matriz de Confusão\n(Threshold: {optimal_threshold:.4f})', fontsize=12, weight='bold')
    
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
# ORQUESTRADOR DO AMBIENTE GLOBAL
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Rodando no dispositivo: {device}")

    MODEL_NAME = "longformer-base"
    HF_PATH = "allenai/longformer-base-4046" if "allenai" in locals() else "allenai/longformer-base-4096"
    BATCH_SIZE = 16                  
    DATASET_PATH = '../../dataset_txt'
    LR = 2e-5                       
    PATIENCE = 5                    
    MAX_EPOCHS = 50
    MAX_SEQUENCE_LENGTH = 4096 
    UNFREEZE_BACKBONE_LAYERS = 1    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Carrega os DataLoaders de forma única fora do laço para poupar I/O
    loader = TokenDataLoader(DATASET_PATH, batch_size=BATCH_SIZE, num_workers=4, max_length=MAX_SEQUENCE_LENGTH)
    train_loader, train_classes = loader.get_loader('train')
    val_loader, _ = loader.get_loader('val')
    test_loader, _ = loader.get_loader('test')
    native_tokenizer = loader.collate_fn.tokenizer
    num_classes = len(train_classes)

    # Cálculo dos Pesos Inversos da Frequência para o balanceamento
    if hasattr(train_loader.dataset, 'labels'): train_labels = np.array(train_loader.dataset.labels)
    elif hasattr(train_loader.dataset, 'targets'): train_labels = np.array(train_loader.dataset.targets)
    else: train_labels = np.array([label for _, label in train_loader.dataset])
        
    count_class_0, count_class_1 = np.sum(train_labels == 0), np.sum(train_labels == 1)
    weight_0 = len(train_labels) / (num_classes * count_class_0)
    weight_1 = len(train_labels) / (num_classes * count_class_1)
    class_weights = torch.tensor([weight_0, weight_1], dtype=torch.float, device=device)

    # Definindo a fila estruturada de experimentos para iteração automática
    EXPERIMENT_STRATEGIES = ["Strategy_A_F1_Fixed", "Strategy_B_Loss_Tuned"]

    for strategy in EXPERIMENT_STRATEGIES:
        print(f"\n" + "#"*80)
        print(f"🚀 INICIANDO PIPELINE: {strategy.upper()}")
        print("#"*80)
        
        # Reseta os geradores pseudo-aleatórios para garantir pesos idênticos na inicialização de ambas
        set_seed(42)

        # Configura caminhos exclusivos com as tags de identificação solicitadas
        pos_fix = f"bs{BATCH_SIZE}_lr{LR}_unfreeze{UNFREEZE_BACKBONE_LAYERS}"
        experiment_dir = f"runs/run_{timestamp}_{strategy}_{pos_fix}"
        os.makedirs(experiment_dir, exist_ok=True)
        checkpoint_path = os.path.join(experiment_dir, f"best_model_{MODEL_NAME}.pth")

        # Aloca o modelo de forma independente na memória
        model = LongformerForSequenceClassification.from_pretrained(HF_PATH, num_labels=num_classes)
        model.resize_token_embeddings(len(native_tokenizer))
        configure_encoder_freezing(model, unfreeze_layers=UNFREEZE_BACKBONE_LAYERS)
        model = model.to(device)

        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-2)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)
        writer = SummaryWriter(log_dir=experiment_dir)

        # Controles de Parada e HistóricosLocais
        patience_counter = 0
        best_monitor_value = 0.0 if strategy == "Strategy_A_F1_Fixed" else float('inf')
        
        history_epochs, history_train_loss, history_val_loss, history_val_f1 = [], [], [], []

        try:
            for epoch in range(1, MAX_EPOCHS + 1):
                start_time = time.time()
                
                train_loss = train(model, train_loader, criterion, optimizer, device, epoch, writer)
                
                # Chamada limpa corrigida com 8 parâmetros posicionalmente corretos
                val_loss, val_f1 = validate(model, val_loader, criterion, device, epoch, writer, native_tokenizer, strategy)
                
                epoch_duration = time.time() - start_time
                mins, secs = divmod(epoch_duration, 60)
                print(f"⏱  Tempo da Época {epoch}: {int(mins)}m {int(secs)}s")
                writer.add_scalar("Time/Epoch_Duration", epoch_duration, epoch)
                
                history_epochs.append(epoch)
                history_train_loss.append(train_loss)
                history_val_loss.append(val_loss)
                history_val_f1.append(val_f1)
                
                scheduler.step(val_loss)
                
                # =============================================================
                # VERIFICAÇÃO SELETIVA DE CHECKPOINT CONFORME A ESTRATÉGIA ATIVA
                # =============================================================
                if strategy == "Strategy_A_F1_Fixed":
                    if val_f1 > best_monitor_value:
                        best_monitor_value = val_f1
                        patience_counter = 0
                        torch.save(model.state_dict(), checkpoint_path)
                        print(f"-> [Estratégia A] Checkpoint salvo: Novo maior F1 Macro ({val_f1:.4f})")
                    else:
                        patience_counter += 1
                        print(f"-> [Estratégia A] Sem melhora no F1 por {patience_counter}/{PATIENCE} épocas.")
                
                else:
                    if val_loss < best_monitor_value:
                        best_monitor_value = val_loss
                        patience_counter = 0
                        torch.save(model.state_dict(), checkpoint_path)
                        print(f"-> [Estratégia B] Checkpoint salvo: Nova menor perda ({val_loss:.4f})")
                    else:
                        patience_counter += 1
                        print(f"-> [Estratégia B] Sem melhora na perda por {patience_counter}/{PATIENCE} épocas.")

                if patience_counter >= PATIENCE:
                    print(f"\n[Early Stopping] {strategy} interrompida na época {epoch}.")
                    break

        except KeyboardInterrupt:
            print(f"\n🛑 {strategy} interrompida via Ctrl+C pelo usuário! Gerando artefatos...")

        # Plotagem dos Gráficos PNG locais da respectiva Run
        if len(history_epochs) > 0:
            plt.figure(figsize=(9, 5))
            plt.plot(history_epochs, history_train_loss, label="Loss Treino", color="#1f77b4", marker='o')
            plt.plot(history_epochs, history_val_loss, label="Loss Validação", color="#d62728", marker='s')
            plt.title(f"Evolução da Perda (Loss) - {strategy}", fontweight='bold')
            plt.grid(True, linestyle="--", alpha=0.6); plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(experiment_dir, "loss_curve.png"), dpi=300); plt.close()

            plt.figure(figsize=(9, 5))
            plt.plot(history_epochs, history_val_f1, label="F1-Score Macro (Val, th=0.5)", color="#2ca02c", marker='^')
            plt.title(f"Evolução do F1-Score Macro - {strategy}", fontweight='bold')
            plt.grid(True, linestyle="--", alpha=0.6); plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(experiment_dir, "f1_macro_curve.png"), dpi=300); plt.close()

        # Resgate dos pesos salvos do melhor ponto da estratégia em execução
        if os.path.exists(checkpoint_path):
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))

        # =========================================================================
        # DEFINIÇÃO DO LIMIAR E EXECUÇÃO DO TESTE CONFORME A METODOLOGIA DA ESTRATÉGIA
        # =========================================================================
        if strategy == "Strategy_A_F1_Fixed":
            optimal_th = 0.5
        else:
            optimal_th = find_optimal_threshold(model, val_loader, device)
        
        # Executa a avaliação e gera o test_metrics.json + matriz de confusão correspondente
        test(model, test_loader, device, experiment_dir, optimal_threshold=optimal_th)
        writer.close()
        
        # Limpeza rápida de VRAM da GPU para a próxima estratégia
        del model, optimizer, scheduler, criterion
        torch.cuda.empty_cache()

    print("\n" + "="*80)
    print(" 🎉 PIPELINE COMPLETO EXECUTADO COM SUCESSO PARA AS DUAS ESTRATÉGIAS! 🎉")
    print("="*80)