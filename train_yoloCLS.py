import os
from datetime import datetime
from ultralytics import YOLO

# ==============================================================================
# CONFIGURAÇÕES DO AMBIENTE E HARDWARE
# ==============================================================================
DATASET_PATH = "dataset_yolo"  # Pasta gerada pelo script anterior
MODELO_BASE = "yolo26x-cls.pt"  # Versão Large do YOLO para Classificação

# ==============================================================================
# HIPERPARAMETROS CENTRALIZADOS (Para montar o nome dinâmico da Run)
# ==============================================================================
EPOCHS = 100
IMGSZ = 224
BATCH = 128
OPTIMIZER = "AdamW"
LR0 = 0.001
PATIENCE = 40

# Gera o nome da run baseado no horário e nos hiperparâmetros escolhidos
curr_time_data = datetime.now().strftime("%Y%m%d_%H%M%S")
run_name = f"run_{curr_time_data}_lr{LR0}_{OPTIMIZER}_res{IMGSZ}_ep{EPOCHS}_pat{PATIENCE}"

# Homologação rápida de segurança antes de disparar o treino
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Erro: A pasta '{DATASET_PATH}' não foi encontrada. "
        "Certifique-se de rodar o script de split primeiro!"
    )

if __name__ == "__main__":
    print(f"--- Inicializando Treinamento com YOLO Classificação ---")
    print(f"Arquitetura: {MODELO_BASE}")
    print(f"Identificador da Rodada: {run_name}\n")

    # 1. Carrega o modelo pré-treinado
    model = YOLO(MODELO_BASE)

    # 2. Dispara o loop de treinamento com os hiperparâmetros cirúrgicos
    results = model.train(
        # Caminhos e identificação da execução
        data=DATASET_PATH,  # Aponta para a raiz (/train, /val e /test internos)
        project="ascii_art_classification",  # Nome do projeto (pasta mãe)
        name=run_name,  # Nome customizado e dinâmico da pasta de logs/pesos
        device=0,  # Força o uso da GPU RTX 5090
        # Dimensões e otimização de processamento
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        workers=8,  # Threads de CPU para carregamento de dados
        # Otimizações de convergência
        optimizer=OPTIMIZER,
        lr0=LR0,
        patience=PATIENCE,
        # --- DESATIVANDO OS BLOCOS PRETOS ---
        erasing=0.0,  # 0.0 desativa o 'Random Erasing' (os blocos que ocultavam a arte)
        # --- Augmentations Permitidas (Invariância Geométrica) ---
        fliplr=0.5,  # 50% de chance de espelhar horizontalmente
        flipud=0.5,  # 50% de chance de espelhar verticalmente
        # --- Augmentations Bloqueadas (Preservação Absoluta de Estrutura) ---
        mosaic=0.0,  # Desativa colagem de múltiplas imagens em uma
        mixup=0.0,  # Desativa sobreposição transparente de duas artes
        auto_augment=None,  # Evita políticas automáticas criadas para fotos reais
        # --- Ajustes de Cor Zerados (ASCII Puro / Tons de Cinza) ---
        hsv_h=0.0,  # Sem alteração de Matiz
        hsv_s=0.0,  # Sem alteração de Saturação
        hsv_v=0.0,  # Sem alteração de Brilho
    )

    print("\n" + "=" * 60)
    print("Treinamento finalizado com sucesso!")
    print("Os pesos e gráficos de evolução foram salvos em:")
    print(f" -> ascii_art_classification/{run_name}/")
    print("=" * 60)