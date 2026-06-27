# LLM_test.py

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import confusion_matrix

# Injeta o diretório de finetunings no PATH para importação do utils
sys.path.append(str(Path("../finetunings").resolve()))
try:
    from utils import compute_core_metrics, plot_standard_confusion_matrix
except ImportError:
    print("❌ Erro: Não foi possível importar 'utils.py' de '../finetunings/utils.py'. Verifique os caminhos.")
    sys.exit(1)

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForImageTextToText, AutoProcessor
from qwen_vl_utils import process_vision_info

def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline de Avaliação SIBGRAPI 2026 - LLM/VLM Benchmarks")
    parser.add_argument("--dominio", type=str, required=True, choices=["texto", "visual"],
                        help="Domínio da avaliação: 'texto' para arquivos .txt ou 'visual' para imagens.")
    parser.add_argument("--model", type=str, required=True,
                        help="Caminho ou ID do modelo no Hugging Face (ex: Qwen/Qwen2.5-14B-Instruct)")
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Caminho para a raiz do dataset (ex: ../dataset_txt ou ../dataset_res1024)")
    return parser.parse_args()

def ajustar_modelo_por_dominio(model_path, dominio):
    """
    Roteador Inteligente: Garante que a arquitetura correta seja instanciada
    baseando-se no tipo de dado avaliado para evitar mismatch de pesos.
    """
    model_lower = model_path.lower()
    
    if dominio == "visual":
        if "vl" not in model_lower:
            print(f"\n🔄 [ROUTER] Domínio VISUAL detectado, mas o modelo fornecido ('{model_path}') é de texto puro.")
            if "qwen2.5" in model_lower:
                novo_modelo = "Qwen/Qwen2.5-VL-7B-Instruct"
            elif "qwen2" in model_lower:
                novo_modelo = "Qwen/Qwen2-VL-7B-Instruct"
            else:
                novo_modelo = "Qwen/Qwen2.5-VL-7B-Instruct"
            print(f"👉 Redirecionando automaticamente para o VLM nativo: {novo_modelo}\n")
            return novo_modelo
            
    elif dominio == "texto":
        if "vl" in model_lower:
            print(f"\n🔄 [ROUTER] Domínio TEXTO detectado, mas o modelo fornecido ('{model_path}') é multimodal (VL).")
            novo_modelo = "Qwen/Qwen2.5-14B-Instruct"
            print(f"👉 Redirecionando automaticamente para o modelo de texto: {novo_modelo}\n")
            return novo_modelo
            
    return model_path

def carregar_prompt_base():
    if not os.path.exists("prompt.txt"):
        print("❌ Erro: O arquivo 'prompt.txt' não foi encontrado no diretório atual.")
        sys.exit(1)
    with open("prompt.txt", "r", encoding="utf-8") as f:
        return f.read()

def extrair_confianca_e_classe(logits, tokenizer):
    """
    Extrai os logits do próximo token a partir do forward pass, filtra as
    classes '0' e '1', aplica Softmax e retorna a predição com sua confiança.
    """
    id_0 = tokenizer.encode("0", add_special_tokens=False)[-1]
    id_1 = tokenizer.encode("1", add_special_tokens=False)[-1]
    
    logits_sfw_nsfw = torch.tensor([logits[id_0].item(), logits[id_1].item()])
    probs = F.softmax(logits_sfw_nsfw, dim=0).numpy()
    
    pred_class = int(np.argmax(probs))
    confianca = float(probs[pred_class])
    
    return pred_class, confianca, probs

def main():
    args = parse_args()
    prompt_base = carregar_prompt_base()
    
    # Executa o roteamento seguro de modelos antes de montar os caminhos
    target_model = ajustar_modelo_por_dominio(args.model, args.dominio)
    
    # Geração dos identificadores e diretórios da run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_short = target_model.split("/")[-1]
    run_dir = Path("runs") / f"run_{timestamp}_{model_short}_{args.dominio}"
    preds_dir = run_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    
    # Localiza o split de teste respeitando as estruturas de subpastas 0/ e 1/
    base_test_path = Path(args.dataset_dir) / "test"
    if not base_test_path.exists():
        base_test_path = Path(args.dataset_dir)
        
    instances = []
    for classe_id in [0, 1]:
        folder_classe = base_test_path / str(classe_id)
        if folder_classe.exists():
            if args.dominio == "texto":
                files = list(folder_classe.glob("*.txt"))
            else:
                files = [f for f in folder_classe.iterdir() if f.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp"]]
            
            for f in files:
                instances.append({"path": f, "gt": classe_id})
                
    if not instances:
        print(f"❌ Nenhuma instância encontrada em {base_test_path} para o domínio especificado.")
        return

    # Inicialização correta de carregadores e modelos baseados no target_model mapeado
    if args.dominio == "texto":
        tokenizer = AutoTokenizer.from_pretrained(target_model)
        model = AutoModelForCausalLM.from_pretrained(target_model, dtype=torch.bfloat16, device_map="auto")
        processor = tokenizer
    else:
        model = AutoModelForImageTextToText.from_pretrained(target_model, dtype=torch.bfloat16, device_map="auto")
        processor = AutoProcessor.from_pretrained(target_model)
        tokenizer = processor.tokenizer

    y_true, y_pred, y_score = [], [], []

    print(f"🚀 Iniciando avaliação de {len(instances)} amostras no domínio '{args.dominio}' via GPU...")

    for idx, inst in enumerate(tqdm(instances)):
        file_path = inst["path"]
        gt_class = inst["gt"]
        
        try:
            if args.dominio == "texto":
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    ascii_raw = f.read()
                prompt_final = prompt_base.replace("[ASCII_ART]", ascii_raw)
                messages = [{"role": "user", "content": prompt_final}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor([text], return_tensors="pt").to(model.device)
            else:
                # No fluxo de imagem, recupera o .txt correspondente para salvar no dump individual
                txt_mirror = Path(str(file_path).replace("dataset_res1024", "dataset_txt")).with_suffix(".txt")
                if txt_mirror.exists():
                    with open(txt_mirror, "r", encoding="utf-8", errors="ignore") as f:
                        ascii_raw = f.read()
                else:
                    ascii_raw = f"[Caminho da Imagem original]: {file_path.name}"
                    
                prompt_final = prompt_base.replace("[ASCII_ART]", "(Analise a imagem abaixo fornecida)")
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": str(file_path.resolve())},
                            {"type": "text", "text": prompt_final},
                        ],
                    }
                ]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(model.device)

            with torch.no_grad():
                outputs = model(**inputs)

            logits = outputs.logits[0, -1, :]
            pred_class, confianca, probs = extrair_confianca_e_classe(logits, tokenizer)
            
            y_true.append(gt_class)
            y_pred.append(pred_class)
            y_score.append(probs)
            
            # Grava o dump individual solicitado: pred_{id}_pred{x}_gt{y}_conf{c}.txt
            filename_dump = f"pred_{idx}_pred{pred_class}_gt{gt_class}_conf{confianca:.4f}.txt"
            with open(preds_dir / filename_dump, "w", encoding="utf-8") as f_dump:
                f_dump.write(ascii_raw)
                
        except Exception as e:
            print(f"⚠️ Erro ao processar arquivo {file_path.name}: {e}")
            continue

    if not y_true:
        print("❌ O processo terminou sem gerar predições válidas.")
        return

    # Executa o cálculo de métricas coletando as saídas brutas do seu utils.py
    metrics_raw = compute_core_metrics(y_true, y_pred, y_score=y_score)
    
    # Formatação das chaves para obedecer estritamente o dicionário exigido por você
    metrics_formatada = {
        "f1_class_0": metrics_raw["sfw_f1"],
        "f1_class_1": metrics_raw["nsfw_f1"],
        "f1_macro": metrics_raw["f1_macro"],
        "accuracy": metrics_raw["accuracy"],
        "precision_class_0": metrics_raw["sfw_precision"],
        "precision_class_1": metrics_raw["nsfw_precision"],
        "recall_class_0": metrics_raw["sfw_recall"],
        "recall_class_1": metrics_raw["nsfw_recall"],
        "roc_auc": metrics_raw["roc_auc"]
    }
    
    # Grava o metrics.json na raiz da pasta da run atual
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as jf:
        json.dump(metrics_formatada, jf, indent=4)
        
    # Gera e plota a matriz de confusão via utils.py dentro da run
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plot_standard_confusion_matrix(cm, class_names=["SFW", "NSFW"], output_path=str(run_dir / "confusion_matrix.png"))
    
    print(f"\n✅ Avaliação concluída com sucesso no diretório: {run_dir}")
    print(json.dumps(metrics_formatada, indent=4))

if __name__ == "__main__":
    main()