import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from ultralytics import YOLO

# ==============================================================================
# CONFIGURAÇÕES DE ENTRADA
# ==============================================================================
# Altere para o caminho exato da pasta da RUN que você deseja avaliar
RUN_PATH = "ascii_art_classification/run_20260603_152022_lr0.001_AdamW_res640_epochs100"
DATASET_TEST_PATH = "dataset_yolo/test"  # Pasta contendo as subpastas '0' e '1'
IMGSZ = 224  # Resolução usada no treino

# Caminho automático para o melhor peso salvo
MODEL_PATH = os.path.join(RUN_PATH, "weights", "best.pt")

# Validação de segurança dos caminhos
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Erro: O arquivo de pesos '{MODEL_PATH}' não foi encontrado."
    )
if not os.path.exists(DATASET_TEST_PATH):
    raise FileNotFoundError(
        f"Erro: A pasta de teste '{DATASET_TEST_PATH}' não foi encontrada."
    )

if __name__ == "__main__":
    print(f"--- Iniciando Avaliação no Conjunto de TESTE ---")
    print(f"Carregando modelo: {MODEL_PATH}")

    # 1. Carrega o modelo treinado
    model = YOLO(MODEL_PATH)

    # 2. Roda a inferência no diretório de teste completo
    print("Rodando predições nas imagens de teste...")
    results = model.predict(
        source=DATASET_TEST_PATH,
        imgsz=IMGSZ,
        conf=0.0,  # Garante que ele vai classificar todas sem descartar por threshold
        device=0,  # GPU RTX 5090
        verbose=False,
    )

    # 3. Extrai as classes reais (True) e as preditas (Pred)
    y_true = []
    y_pred = []

    for r in results:
        # r.path guarda o caminho completo da imagem, ex: 'dataset_yolo/test/0/img_123.png'
        # Pegamos o nome da pasta imediatamente anterior ao arquivo para saber a classe real
        classe_real_str = os.path.basename(os.path.dirname(r.path))

        y_true.append(int(classe_real_str))
        y_pred.append(int(r.probs.top1))  # Índice da classe com maior probabilidade

    # 4. Cálculo das Métricas Finais
    print("Calculando métricas...")
    # Como o dataset é binário e desbalanceado, focamos na classe '1' para Precision/Recall/F1
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    accuracy = accuracy_score(
        y_true, y_pred
    )  # "Só de keke", como solicitado kkk
    cm = confusion_matrix(y_true, y_pred)
    rep_completo = classification_report(
        y_true, y_pred, target_names=["Classe 0", "Classe 1"], zero_division=0
    )

    # 5. Salva as métricas em formato TXT dentro da pasta da Run
    txt_output_path = os.path.join(RUN_PATH, "metricas_teste.txt")
    with open(txt_output_path, "w", encoding="utf-8") as f:
        f.write("==================================================\n")
        f.write("          MÉTRICAS DO CONJUNTO DE TESTE           \n")
        f.write("==================================================\n\n")
        f.write(f"Modelo avaliado: {MODEL_PATH}\n")
        f.write(f"Total de amostras avaliadas: {len(y_true)}\n\n")
        f.write(f"F1-Score (Classe 1): {f1:.4f}\n")
        f.write(f"Precision (Classe 1): {precision:.4f}\n")
        f.write(f"Recall (Classe 1): {recall:.4f}\n")
        f.write(
            f"Acurácia Geral (Puramente de keke): {accuracy:.4f} ({accuracy*100:.2f}%)\n\n"
        )
        f.write("--- Relatório de Classificação Completo ---\n")
        f.write(rep_completo)

    print(f"-> Métricas salvas com sucesso em: {txt_output_path}")

    # 6. Gera e salva o Plot da Matriz de Confusão
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predito 0", "Predito 1"],
        yticklabels=["Real 0", "Real 1"],
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
    )
    plt.title("Matriz de Confusão - Dataset de Teste", fontsize=12, pad=15)
    plt.ylabel("Verdadeiro", fontsize=11)
    plt.xlabel("Predito", fontsize=11)

    plot_output_path = os.path.join(RUN_PATH, "matriz_confusao_teste.png")
    plt.savefig(plot_output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"-> Gráfico da matriz de confusão salvo em: {plot_output_path}")
    print("\nProcesso finalizado!")