# test.py
import os
import json
import torch
import numpy as np
import transformers
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from transformers import ViTImageProcessor, ViTForImageClassification, TrainingArguments

# Importações locais do ecossistema
from custom_trainer import CustomLossTrainer
from data_loader import get_prepared_dataset, collate_fn
from utils import compute_core_metrics

transformers.utils.logging.set_verbosity_error()

def run_test_evaluation(model_path, output_dir, data_dir="../../dataset_yolo_res224"):
    """
    Submete o checkpoint final ao split de teste oculto.
    Gera relatórios de métricas, plota a matriz de confusão e armazena os PNGs 
    individuais nomeados com predição, ground truth e valor de confiança.
    """
    print(f"\n🎯 [AVALIAÇÃO DE TESTE] Inicializando o ambiente do modelo...")
    
    # Carrega os componentes a partir do diretório final de pesos salvos
    processor = ViTImageProcessor.from_pretrained(model_path)
    model = ViTForImageClassification.from_pretrained(model_path)
    
    prepared_ds = get_prepared_dataset(data_dir=data_dir, processor=processor)
    test_dataset = prepared_ds["test"]

    test_args = TrainingArguments(
        output_dir=output_dir,
        per_device_eval_batch_size=32,
        bf16=True,
        report_to="none",
        disable_tqdm=False,
        dataloader_num_workers=4,
        dataloader_pin_memory=True
    )

    def compute_metrics_placeholder(p):
        preds = np.argmax(p.predictions, axis=1)
        return compute_core_metrics(y_true=p.label_ids, y_pred=preds)

    evaluator = CustomLossTrainer(
        model=model,
        args=test_args,
        eval_dataset=test_dataset,
        processing_class=processor,
        data_collator=collate_fn,
        compute_metrics=compute_metrics_placeholder
    )

    print(f"🎯 Inferindo {len(test_dataset)} instâncias do conjunto de teste...")
    predictions_output = evaluator.predict(test_dataset)
    
    logits = predictions_output.predictions
    references = predictions_output.label_ids.astype(int).tolist()
    predictions = np.argmax(logits, axis=1).astype(int).tolist()

    # ── CÁLCULO DAS CONFIANÇAS (SOFTMAX COMPORTADO) ──
    # Subtrai o max para estabilidade numérica contra overflow
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    confidences = np.max(probs, axis=1).tolist()

    # Cria diretório exclusivo para os PNGs dentro da run atual
    images_output_dir = os.path.join(output_dir, "predicted_images")
    os.makedirs(images_output_dir, exist_ok=True)
    print(f"🖼️  Exportando imagens individuais para inspeção em: '{images_output_dir}'")

    # ── LOOP DE SALVAMENTO DOS PNGs ──
    for i in range(len(test_dataset)):
        pred = predictions[i]
        gt = references[i]
        conf = confidences[i]
        
        sample = test_dataset[i]
        if "pixel_values" in sample:
            img_tensor = sample["pixel_values"]
            
            # Garante conversão limpa para numpy array
            if isinstance(img_tensor, torch.Tensor):
                img_np = img_tensor.cpu().numpy()
            else:
                img_np = np.array(img_tensor)
            
            # Transpõe de [C, H, W] para [H, W, C] exigido pelo imshow do Matplotlib
            if img_np.ndim == 3 and img_np.shape[0] in [1, 3]:
                img_np = np.transpose(img_np, (1, 2, 0))
            
            # Desnormalização inversa do ViT (Garante retorno do intervalo [-1, 1] para [0, 1])
            img_np = (img_np * 0.5) + 0.5
            img_np = np.clip(img_np, 0, 1)
            
            if img_np.shape[-1] == 1:
                img_np = np.squeeze(img_np, axis=-1)
                
            # Renderização isolada em memória
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(img_np)
            ax.axis('off')
            
            # Define cor do texto: Verde se o modelo acertou, Vermelho se errou
            text_color = "green" if pred == gt else "red"
            
            # Adiciona a estampa com a confiança do modelo no canto superior esquerdo da imagem
            ax.text(8, 18, f"Conf: {conf*100:.2f}%", color=text_color, fontsize=11, 
                    weight='bold', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
            
            # Máscara de nome solicitada: test_{id}_pred{X}_gt{Y}.png
            img_filename = f"test_{i}_pred{pred}_gt{gt}.png"
            plt.savefig(os.path.join(images_output_dir, img_filename), bbox_inches='tight', dpi=150)
            plt.close(fig)  # 🔥 Limpeza de cache obrigatória para evitar vazamento de memória RAM

    # 1. SALVAMENTO DOS PAREAMENTOS EXATOS (Predição vs Alvo em JSON)
    predictions_log_path = os.path.join(output_dir, "test_predictions.json")
    with open(predictions_log_path, "w") as f:
        json.dump({
            "total_samples": len(references),
            "y_true": references,
            "y_pred": predictions,
            "confidences": confidences
        }, f)
    print(f"💾 Registro numérico estruturado gravado em: '{predictions_log_path}'")

    # 2. CÁLCULO E EXPORTAÇÃO DAS MÉTRICAS GLOBAIS
    test_res = compute_core_metrics(y_true=np.array(references), y_pred=np.array(predictions))
    
    report_path = os.path.join(output_dir, "final_experiment_report.json")
    with open(report_path, "w") as f:
        json.dump({
            "model_tested": model_path,
            "test_evaluation": {
                "f1_macro": test_res["f1_macro"],
                "accuracy": test_res["accuracy"],
                "precision_macro": test_res["precision_macro"],
                "recall_macro": test_res["recall_macro"],
                "sfw_f1": test_res["sfw_f1"],
                "sfw_precision": test_res["sfw_precision"],
                "sfw_recall": test_res["sfw_recall"],
                "nsfw_f1": test_res["nsfw_f1"],
                "nsfw_precision": test_res["nsfw_precision"],
                "nsfw_recall": test_res["nsfw_recall"],
            }
        }, f, indent=4)
    print(f"📊 Relatório estatístico consolidado em: '{report_path}'")

    # 3. PLOTAGEM DA MATRIZ DE CONFUSÃO
    cm = confusion_matrix(references, predictions, labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["SFW (0)", "NSFW (1)"])
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title("Matriz de Confusão - Conjunto de Teste")
    
    matrix_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(matrix_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"🖼️  Gráfico de matriz de confusão exportado para: '{matrix_path}'")
    
    print(f"\n🚀 [SUCESSO] Avaliação concluída. F1-Macro obtido no teste: {test_res['f1_macro']:.4f}\n")
    return test_res["f1_macro"]