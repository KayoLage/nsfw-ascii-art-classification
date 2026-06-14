import os
import random
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import torchvision.models as models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

# Importando o loader customizado adaptável
from finetunings.Resnet.data_loader import ASCIIDataLoader

# Forçar reproducibilidade (Opcional, mas recomendado)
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
    """
    Controla o fine-tuning da ResNet.
    No PyTorch, as camadas da ResNet são divididas em 4 blocos principais: layer1, layer2, layer3, layer4.
    Se unfreeze_groups = 1: Descongela apenas a layer4 e a FC.
    Se unfreeze_groups = 2: Descongela layer3, layer4 e a FC.
    """
    # Primeiro, congela absolutamente tudo
    for param in model.parameters():
        param.requires_grad = False
        
    # Mapeamento dos blocos finais da ResNet
    backbone_blocks = [model.layer4, model.layer3, model.layer2, model.layer1]
    
    # Descongela os blocos sequencialmente de trás para frente baseado no parâmetro
    for i in range(min(unfreeze_groups, len(backbone_blocks))):
        for param in backbone_blocks[i].parameters():
            param.requires_grad = True
            
    # A camada de classificação (FC) SEMPRE precisa estar descongelada para o treino
    for param in model.fc.parameters():
        param.requires_grad = True


# ==========================================
# PIPELINE DE TREINO, VALIDAÇÃO E TESTE
# ==========================================
def train(model, loader, criterion, optimizer, device, epoch, writer):
    model.train()
    running_loss = 0.0
    total_samples = 0
    
    print(f"\n--- Época {epoch} ---")
    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        total_samples += images.size(0)
        
    epoch_loss = running_loss / total_samples
    print(f"[Treino] Loss: {epoch_loss:.4f}")
    
    # Escreve no TensorBoard
    writer.add_scalar("Loss/Train", epoch_loss, epoch)
    return epoch_loss


def validate(model, loader, criterion, device, epoch, writer, num_classes, class_names):
    model.eval()
    running_loss = 0.0
    total_samples = 0
    
    all_targets = []
    all_predictions = []
    
    # Estruturas separadas para garantir exatamente 5 de cada classe (0 e 1)
    viz_class_0 = {'images': [], 'targets': [], 'preds': [], 'confs': []}
    viz_class_1 = {'images': [], 'targets': [], 'preds': [], 'confs': []}
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            total_samples += images.size(0)
            
            # Calcula as probabilidades e predições
            probabilities = torch.softmax(outputs, dim=1)
            confidences, predicted = probabilities.max(1)
            
            all_targets.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            
            # Coleta seletiva por classe real (Target)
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
    
    # --- GERANDO O PAINEL DE 2 LINHAS X 5 COLUNAS ---
    if len(viz_class_0['images']) > 0 or len(viz_class_1['images']) > 0:
        fig, axes = plt.subplots(2, 5, figsize=(16, 7))
        
        # Função auxiliar interna para preencher uma linha da grade do Matplotlib
        def populate_row(row_idx, data_dict, class_title):
            for col_idx in range(5):
                ax = axes[row_idx, col_idx]
                
                # Se houver imagem disponível para esta coluna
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
                    # Deixa o subplot vazio caso falte imagem no dataset
                    ax.text(0.5, 0.5, f'Sem amostra\n{class_title}', ha='center', va='center', fontsize=10, color='gray')
                
                ax.axis('off')

        # Linha 0 -> Amostras da Classe 0 | Linha 1 -> Amostras da Classe 1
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
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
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

    # Definição dos seus hiperparâmetros
    MODEL_NAME = "resnet18"         
    BATCH_SIZE = 1                  
    DATASET_PATH = 'dataset_resnet'
    LR = 1e-4
    PATIENCE = 5                     
    MAX_EPOCHS = 50
    
    # Controla quantos blocos convolucionais traseiros da ResNet serão treinados (Máximo: 4)
    UNFREEZED_BACKBONE_LAYERS = 0

    # Configuração dinâmica de pastas: runs/{model}/run_{time_stamp}_{pos_fix_hyperparameters}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pos_fix_hyperparameters = f"bs{BATCH_SIZE}_lr{LR}_unfreeze{UNFREEZED_BACKBONE_LAYERS}"
    experiment_dir = f"runs/{MODEL_NAME}/run_{timestamp}_{pos_fix_hyperparameters}"
    
    os.makedirs(experiment_dir, exist_ok=True)
    checkpoint_path = os.path.join(experiment_dir, f"best_model_{MODEL_NAME}.pth")
    
    print(f"Resultados e checkpoints serão salvos em: {experiment_dir}")

    # 1. Inicializando os DataLoaders Adaptativos
    factory = ASCIIDataLoader(DATASET_PATH, batch_size=BATCH_SIZE, num_workers=4)
    train_loader, train_classes = factory.get_loader('train')
    val_loader, _ = factory.get_loader('val')
    test_loader, _ = factory.get_loader('test')
    
    num_classes = len(train_classes)
    print(f"Dataset carregado dinamicamente com {num_classes} classes: {train_classes}")

    # 2. Configurando a arquitetura escolhida dinamicamente com Pesos Pré-Treinados
    print(f"Instanciando o modelo {MODEL_NAME} com pesos pré-treinados...")
    try:
        model = models.get_model(MODEL_NAME, weights="DEFAULT")
    except ValueError:
        raise ValueError(f"Modelo '{MODEL_NAME}' não foi reconhecido pelo torchvision.models. Verifique a grafia.")
    
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    
    configure_backbone_freezing(model, unfreeze_groups=UNFREEZED_BACKBONE_LAYERS)
    model = model.to(device)

    # 3. Definição de Otimizador, Loss e Scheduler
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)

    # 4. Inicializando Inicializadores de Monitoramento (TensorBoard) apontando para a pasta dinâmica
    writer = SummaryWriter(log_dir=experiment_dir)

    # Variáveis de controle de Early Stopping e Checkpoint
    best_val_loss = float('inf')
    patience_counter = 0

    # 5. Loop Principal
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train(model, train_loader, criterion, optimizer, device, epoch, writer)
        val_loss, val_acc = validate(model, val_loader, criterion, device, epoch, writer, num_classes, train_classes)
        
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

    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
    
    test(model, test_loader, device, num_classes)
    writer.close()