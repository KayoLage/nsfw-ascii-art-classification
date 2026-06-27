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
    print("❌ Erro: Não foi possível importar 'utils.py' de '../finetunings/utils.py'. Check os caminhos.")
    sys.exit(1)

from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline de Avaliação com Extração de Métricas e Confiança")
    parser.add_argument("--dominio", type=str, required=True, choices=["texto", "visual"],
                        help="Domínio da avaliação: 'texto' para arquivos .txt ou 'visual' para imagens.")
    parser.add_argument("--model", type=str, required=True,
                        help="Caminho ou ID do modelo no Hugging Face (ex: Qwen/Qwen2.5-7B-Instruct)")
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Caminho para a raiz do dataset (ex: ../dataset_txt ou ../dataset_res1024)")
    return parser.parse_args()

def carregar_prompt_base():
    if not os.path.exists("prompt.txt"):
        print("❌ Erro: O arquivo 'prompt.txt' não foi encontrado no diretório atual.")
        sys.exit(1)
    with open("prompt.txt", "r", encoding="utf-8") as f:
        return f.read()

def extrair_confianca_e_classe(outputs, tokenizer):
    """
    Extrai os logits do primeiro token gerado, isola os tokens '0' e '1',
    aplica Softmax e retorna a classe predita, a confiança e as probabilidades de ambas.
    """
    # Pega os logits do primeiro token gerado: formato [1, tamanho_vocab]
    logits = outputs.scores[0][0]
    
    # Identifica dinamicamente os IDs dos tokens '0' e '1' no vocabulário do modelo
    id_0 = tokenizer.encode("0", add_special_tokens=False)[-1]
    id_1 = tokenizer.encode("1", add_special_tokens=False)[-1]
    
    # Isola os logits das duas classes de interesse
    logits_sfw_nsfw = torch.tensor([logits[id_0].item(), logits[id_1].item()])
    probs = F.softmax(logits_sfw_nsfw, dim=0).numpy() # [prob_0, prob_1]
    
    pred_class = int(np.argmax(probs))
    confianca = float(probs[pred_class])
    
    return pred_class, confianca, probs

def main():
    args = parse_args()
    prompt_base = carregar_prompt_base()
    
    # Definição e criação da árvore de diretórios da run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_short = args.model.split("/")[-1]
    run_dir = Path("runs") / f"run_{timestamp}_{model_short}_{args.dominio}"
    preds_dir = run_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    
    # Localiza o split de teste mapeando as subpastas de classes 0 e 1
    base_test_path = Path(args.dataset_dir) / "test"
    if not base_test_path.exists():
        base_test_path = Path(args.dataset_dir) # Fallback caso a raiz já seja o split
        
    # Coleta arquivos e mapeia o ground truth com base na estrutura de pastas (test/0/ e test/1/)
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

    # Inicialização dos modelos e tokenizers/processors
    if args.dominio == "texto":
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
        processor = tokenizer
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
        processor = AutoProcessor.from_pretrained(args.model)
        tokenizer = processor.tokenizer

    y_true = []
    y_pred = []
    y_score = []

    print(f"🚀 Iniciando avaliação de {len(instances)} amostras no domínio '{args.dominio}'...")

    for idx, inst in enumerate(tqdm(instances)):
        file_path = inst["path"]
        gt_class = inst["gt"]
        
        try:
            # Carrega o conteúdo bruto do ASCII Art para salvar no dump individual posterior
            if args.dominio == "texto":
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    ascii_raw = f.read()
                prompt_final = prompt_base.replace("[ASCII_ART]", ascii_raw)
                messages = [{"role": "user", "content": prompt_final}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor([text], return_tensors="pt").to(model.device)
            else:
                # No fluxo visual, assumimos que há uma versão texto correspondente para salvar no dump
                # Tenta buscar o .txt equivalente na pasta paralela se disponível, caso contrário salva o nome do arquivo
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

            # Executa a inferência forçando o retorno de pontuações de logit para o cálculo de probabilidades
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=1,
                    temperature=0.0,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True
                )
            
            # Processa as saídas numéricas e calcula confiança via distribuição Softmax local
            pred_class, confianca, probs = extrair_confianca_e_classe(outputs, tokenizer)
            
            y_true.append(gt_class)
            y_pred.append(pred_class)
            y_score.append(probs) # Passa o par [prob_0, prob_1] completo para o roc_auc do utils
            
            # Grava o arquivo de predição individual solicitado
            # Nome padrão: pred_{id}_pred{x}_gt{y}_conf{c}.txt
            filename_dump = f"pred_{idx}_pred{pred_class}_gt{gt_class}_conf{confianca:.4f}.txt"
            with open(preds_dir / filename_dump, "w", encoding="utf-8") as f_dump:
                f_dump.write(ascii_raw)
                
        except Exception as e:
            print(f"⚠️ Erro ao processar arquivo {file_path.name}: {e}")
            continue

    if not y_true:
        print("❌ Nenhuma métrica pôde ser calculada pois todas as predições falharam.")
        return

    # Executa o cálculo das métricas nativas do seu utils.py
    metrics_raw = compute_core_metrics(y_true, y_pred, y_score=y_score)
    
    # Mapeamento do formato retornado pelo utils para o layout exato de chaves requisitado por você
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
    
    # Salva o arquivo JSON de métricas diretamente na raiz da run
    json_path = run_dir / "metrics.json"
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(metrics_formatada, jf, indent=4)
        
    # Gera a matriz de confusão e plota usando a função do seu utils.py
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    matrix_path = run_dir / "confusion_matrix.png"
    plot_standard_confusion_matrix(cm, class_names=["SFW", "NSFW/Café"], output_path=str(matrix_path))
    
    print(f"\n✅ Run concluída e salva com sucesso!")
    print(f"📊 Resultados em: {run_dir}")
    print(json.dumps(metrics_formatada, indent=2))

if __name__ == "__main__":
    main()