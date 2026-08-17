# LongFormer/test.py
import os
import sys
# Garante que o Python encontre o utils.py localizado na pasta pai (finetunings/)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# Garante que o Python encontre o set_global_seed.py na raiz do projeto (dois níveis acima)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


import json
import torch
import numpy as np
import re
from datetime import datetime
from transformers import LongformerForSequenceClassification
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

from data_loader import TokenDataLoader
from utils import compute_core_metrics, plot_standard_confusion_matrix
from set_global_seed import set_global_seed

def run_evaluation(run_path, dataset_path, loss_type, threshold=0.5, max_sequence_length=4096):
    
    set_global_seed()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_NAME = "longformer-base"
    HF_PATH = "allenai/longformer-base-4096"
    checkpoint_path = os.path.join(run_path, f"best_model_{MODEL_NAME}.pth")
    
    print(f"\n--- Executando Avaliação Definitiva no Conjunto de TESTE (Longformer) ---")
    print(f"Aplicando Limiar Fixo: {threshold:.4f}")
    print(f"Buscando textos em: {dataset_path}")
    
    # Recarrega o loader de teste de forma isolada
    loader = TokenDataLoader(dataset_path, batch_size=4, num_workers=2, max_length=max_sequence_length)
    test_loader, train_classes = loader.get_loader('test')
    tokenizer = loader.collate_fn.tokenizer
    
    # --- RECUPERAÇÃO DOS IDS E CAMINHOS REAIS DOS ARQUIVOS ---
    real_ids = []
    real_paths = []  
    try:
        dataset_obj = test_loader.dataset
        if hasattr(dataset_obj, 'file_paths'):
            paths = dataset_obj.file_paths
        elif hasattr(dataset_obj, 'samples'):
            paths = [s[0] if isinstance(s, tuple) else s for s in dataset_obj.samples]
        elif hasattr(dataset_obj, 'files'):
            paths = dataset_obj.files
        else:
            paths = []
            
        for p in paths:
            real_paths.append(p)
            # Proteção: só tenta extrair o ID numérico se p for uma string curta de caminho de arquivo
            if isinstance(p, str) and len(p) < 255:
                match = re.search(r'ascii_(\d+)\.txt', os.path.basename(p))
                real_ids.append(match.group(1) if match else None)
            else:
                real_ids.append(None)
    except Exception as e:
        print(f"⚠️ Não foi possível mapear os IDs originais automaticamente: {e}")
        real_ids = []
        real_paths = []

    # Recarrega a arquitetura e os pesos recordistas
    model = LongformerForSequenceClassification.from_pretrained(HF_PATH, num_labels=len(train_classes))
    model.resize_token_embeddings(len(tokenizer))
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    all_targets, all_class_1_probs = [], []
    all_decoded_texts = []
    
    with torch.no_grad():
        for batch_inputs, labels in test_loader:
            input_ids = batch_inputs["input_ids"].to(device)
            attention_mask = batch_inputs["attention_mask"].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probabilities = torch.softmax(outputs.logits, dim=1)
            
            all_targets.extend(labels.cpu().numpy())
            all_class_1_probs.extend(probabilities[:, 1].cpu().numpy())
            
            # Se não mapeou os arquivos físicos por algum motivo, usa a decodificação como Fallback de segurança
            if not real_paths:
                for ids in batch_inputs["input_ids"]:
                    text_decoded = tokenizer.decode(ids, skip_special_tokens=True)
                    all_decoded_texts.append(text_decoded)
                
    all_targets = np.array(all_targets)
    all_class_1_probs = np.array(all_class_1_probs)
    final_preds = (all_class_1_probs >= threshold).astype(int)
    
    # --- CARREGAMENTO DO TEXTO BRUTO ORIGINAL (CORRIGIDO) ---
    if real_paths and len(real_paths) == len(all_targets):
        # Verifica rigorosamente se o elemento é um caminho válido de string no disco de tamanho aceitável
        if isinstance(real_paths[0], str) and len(real_paths[0]) < 255 and os.path.exists(real_paths[0]) and os.path.isfile(real_paths[0]):
            print("💾 Carregando os textos originais direto do disco para preservar a ASCII Art intacta...")
            for p in real_paths:
                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                    all_decoded_texts.append(f.read())
        else:
            print("✨ Os dados em memória já correspondem ao texto bruto das artes ASCII! Ignorando leitura de disco...")
            all_decoded_texts = real_paths
            
    elif real_paths:
        print("⚠️ Desalinhamento detectado entre os caminhos físicos e o número de predições. Usando fallback por tokens.")
        all_decoded_texts = []
        with torch.no_grad():
            for batch_inputs, _ in test_loader:
                for ids in batch_inputs["input_ids"]:
                    all_decoded_texts.append(tokenizer.decode(ids, skip_special_tokens=True))

    txt_preds_dir = os.path.join(run_path, "preds_txt_test")
    os.makedirs(txt_preds_dir, exist_ok=True)
    
    for idx, text_content in enumerate(tqdm(all_decoded_texts, desc="Salvando Arquivos TXT Anotados")):
        gt_class = all_targets[idx]
        pred_class = final_preds[idx]
        
        prob_class_1 = all_class_1_probs[idx]
        conf = prob_class_1 if pred_class == 1 else (1.0 - prob_class_1)
        
        file_id = real_ids[idx] if (idx < len(real_ids) and real_ids[idx] is not None) else str(idx)
        filename = f"img_{file_id}_pred{pred_class}_gt{gt_class}_conf{conf:.4f}.txt"
        
        with open(os.path.join(txt_preds_dir, filename), "w", encoding="utf-8") as f:
            f.write(text_content)
            
    # Computa as métricas robustas
    test_res = compute_core_metrics(y_true=all_targets, y_pred=final_preds)
    
    test_metrics_report = {
        # Nome canônico do modelo: é por ele que test_kfold.py agrupa os folds e
        # nomeia reports/test_metrics_<modelo>_cv.json. Sem este campo, o
        # agrupamento cairia no nome da pasta e poderia divergir do arquivo que
        # main.py grava, fazendo o mesmo modelo aparecer duas vezes na análise.
        "model_architecture": "longformer-base",
        "f1_class_0": test_res["sfw_f1"],
        "f1_class_1": test_res["nsfw_f1"],
        "f1_macro": test_res["f1_macro"],
        "accuracy": test_res["accuracy"],
        "precision_class_0": test_res["sfw_precision"],
        "precision_class_1": test_res["nsfw_precision"],
        "recall_class_0": test_res["sfw_recall"],
        "recall_class_1": test_res["nsfw_recall"],
        "roc_auc": test_res["roc_auc"]
    }
    
    with open(os.path.join(run_path, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_metrics_report, f, indent=4, ensure_ascii=False)
        
    cm = confusion_matrix(all_targets, final_preds)
    plot_standard_confusion_matrix(
        cm=cm, 
        class_names=["SFW", "NSFW"],
        output_path=os.path.join(run_path, "confusion_matrix_test.png")
    )
    
    print("\n" + "=" * 70)
    print("📊 MÉTRICAS FINAIS NO CONJUNTO DE TESTE (LONGFORMER):")
    print(f"   F1-Macro:                {test_metrics_report['f1_macro']:.4f}")
    print(f"   Accuracy:                {test_metrics_report['accuracy']:.4f}")
    print(f"   F1 Classe 0:             {test_metrics_report['f1_class_0']:.4f}")
    print(f"   F1 Classe 1:             {test_metrics_report['f1_class_1']:.4f}")
    print(f"   Recall Classe 1:         {test_metrics_report['recall_class_1']:.4f}")
    print("=" * 70)
    
    del model
    torch.cuda.empty_cache()
    return test_res["f1_macro"]

if __name__ == "__main__":
    # Configure os caminhos na mão aqui se preferir rodar direto pela IDE:
    MINHA_RUN = "./runs/run_20260629_013208_unfreeze2_bs16_lr5e-05_loss_ce"
    MEU_DATASET = "../../data/dataset_txt"
    
    run_evaluation(
        run_path=MINHA_RUN,
        dataset_path=MEU_DATASET,
        loss_type="cross_entropy",
        threshold=0.5,
        max_sequence_length=4096
    )