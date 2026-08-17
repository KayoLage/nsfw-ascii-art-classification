# ==============================================================================
# SUPER PATCH DE SEGURANÇA (OBRIGATÓRIO NAS PRIMEIRAS LINHAS)
# ==============================================================================
import sys
import torch

import os
import json
import argparse
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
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
                        help="Caminho para a raiz do dataset (ex: ../data/dataset_txt ou ../data/dataset_res1024)")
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
                print('Usando modelo Qwen2.5')
            elif "qwen2" in model_lower:
                novo_modelo = "Qwen/Qwen2-VL-7B-Instruct"
                print('Usando modelo Qwen2.0')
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
    Extrai de forma robusta as probabilidades para as classes '0' e '1',
    considerando variações de tokenização e monitorando o token real vencedor.
    """
    # Identifica o token que REALMENTE ganhou o maior logit global (Sanity Check)
    id_ganhador = torch.argmax(logits).item()
    token_real_ganhador = tokenizer.decode([id_ganhador])
    
    # Mapeia variações comuns com e sem espaço
    tokens_0 = [tokenizer.encode("0", add_special_tokens=False)[-1], 
                tokenizer.encode(" 0", add_special_tokens=False)[-1]]
    tokens_1 = [tokenizer.encode("1", add_special_tokens=False)[-1], 
                tokenizer.encode(" 1", add_special_tokens=False)[-1]]
    
    tokens_0 = list(set(tokens_0))
    tokens_1 = list(set(tokens_1))
    
    # Consolida os logits de forma numericamente estável usando logsumexp
    logit_0 = torch.logsumexp(logits[tokens_0], dim=0).item()
    logit_1 = torch.logsumexp(logits[tokens_1], dim=0).item()
    
    logits_sfw_nsfw = torch.tensor([logit_0, logit_1])
    probs = F.softmax(logits_sfw_nsfw, dim=0).numpy()
    
    pred_class = int(np.argmax(probs))
    confianca = float(probs[pred_class])
    
    return pred_class, confianca, probs, token_real_ganhador

def carregar_modelo_e_processador(target_model, dominio):
    """
    Carrega o checkpoint no formato certo para o domínio e devolve
    (model, processor, tokenizer). Extraído de main() para que a avaliação
    K-Fold (zero_shot_kfold.py) reutilize exatamente o mesmo carregamento,
    em vez de manter uma segunda cópia que pode divergir.
    """
    # Inicialização Otimizada para o hardware da RTX 5090 (BF16 Nativo + SDPA Nativo do Torch)
    print(f"📦 Carregando {target_model} em bfloat16 puro...")
    if dominio == "texto":
        tokenizer = AutoTokenizer.from_pretrained(target_model)
        model = AutoModelForCausalLM.from_pretrained(
            target_model,
            dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa"  # usa o motor nativo do PyTorch
        )
        processor = tokenizer
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            target_model,
            dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa"
        )
        processor = AutoProcessor.from_pretrained(target_model)
        tokenizer = processor.tokenizer

    return model, processor, tokenizer


def inferir_instancia(model, processor, tokenizer, prompt_base, file_path, dominio):
    """
    Roda a inferência zero-shot de UMA instância e devolve
    (pred_class, confianca, probs) — ou None se a amostra não pôde ser avaliada.

    Mantém o fallback de truncagem em caso de OOM na GPU (domínio texto), que é
    o que permite processar as ASCII arts mais longas do dataset.
    """
    tentar_com_truncagem = False
    ascii_raw = ""

    if dominio == "texto":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            ascii_raw = f.read()

    try:
        if dominio == "texto":
            prompt_final = prompt_base.replace("[ASCII_ART]", ascii_raw)
            messages = [{"role": "user", "content": prompt_final}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor([text], return_tensors="pt").to(model.device)
        else:
            prompt_final = prompt_base.replace("[ASCII_ART]", "(Analise a imagem abaixo fornecida)")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(Path(file_path).resolve())},
                        {"type": "text", "text": prompt_final},
                    ],
                }
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                               padding=True, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model(**inputs)

    except RuntimeError as e:
        if "CUDA out of memory" in str(e) and dominio == "texto":
            tqdm.write(f"⚠️ OOM em {Path(file_path).name}. Liberando cache e truncando...")
            tentar_com_truncagem = True
        else:
            tqdm.write(f"❌ Erro irrecuperável em {Path(file_path).name}: {e}")
            return None

    if tentar_com_truncagem:
        try:
            torch.cuda.empty_cache()
            ascii_truncado = ascii_raw[:3500] + "\n[Texto truncado por limitação de contexto]"
            prompt_final = prompt_base.replace("[ASCII_ART]", ascii_truncado)
            messages = [{"role": "user", "content": prompt_final}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor([text], return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model(**inputs)
        except Exception as e_fallback:
            tqdm.write(f"❌ Falha persistente com truncagem em {Path(file_path).name}: {e_fallback}")
            return None

    try:
        logits = outputs.logits[0, -1, :]
        pred_class, confianca, probs, _token_real = extrair_confianca_e_classe(logits, tokenizer)
        return pred_class, confianca, probs
    except Exception as e_post:
        tqdm.write(f"⚠️ Erro pós-inferência em {Path(file_path).name}: {e_post}")
        return None


def main():
    args = parse_args()
    prompt_base = carregar_prompt_base()
    
    target_model = ajustar_modelo_por_dominio(args.model, args.dominio)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_short = target_model.split("/")[-1]
    run_dir = Path("runs") / f"run_{timestamp}_{model_short}_{args.dominio}"
    preds_dir = run_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    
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

    model, processor, tokenizer = carregar_modelo_e_processador(target_model, args.dominio)

    y_true, y_pred, y_score = [], [], []

    print(f"🚀 Iniciando avaliação de {len(instances)} amostras no domínio '{args.dominio}' via RTX 5090...")

    for idx, inst in enumerate(tqdm(instances)):
        file_path = inst["path"]
        gt_class = inst["gt"]
        
        tentar_com_truncagem = False
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            ascii_raw = f.read()

        try:
            if args.dominio == "texto":
                prompt_final = prompt_base.replace("[ASCII_ART]", ascii_raw)
                messages = [{"role": "user", "content": prompt_final}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor([text], return_tensors="pt").to(model.device)
            else:
                # Trata o espelhamento textual no fluxo visual de forma segura
                txt_mirror = Path(str(file_path).replace("dataset_res224", "dataset_txt")).with_suffix(".txt")
                if txt_mirror.exists():
                    with open(txt_mirror, "r", encoding="utf-8", errors="ignore") as f:
                        ascii_raw_dump = f.read()
                else:
                    ascii_raw_dump = f"[Caminho da Imagem original]: {file_path.name}"
                    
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

        except RuntimeError as e:
            if "CUDA out of memory" in str(e) and args.dominio == "texto":
                tqdm.write(f"⚠️ OOM detectado no arquivo {file_path.name}. Liberando cache e aplicando truncagem...")
                tentar_com_truncagem = True
            else:
                tqdm.write(f"❌ Erro crítico irrecuperável no arquivo {file_path.name}: {e}")
                continue

        # Fallback de processamento resiliente se estourar a VRAM da GPU
        if tentar_com_truncagem:
            try:
                del inputs
                torch.cuda.empty_cache()
                
                # Trunca a entrada de texto para um limite seguro de caracteres
                ascii_truncado = ascii_raw[:3500] + "\n[Texto truncado por limitação de contexto]"
                prompt_final = prompt_base.replace("[ASCII_ART]", ascii_truncado)
                messages = [{"role": "user", "content": prompt_final}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor([text], return_tensors="pt").to(model.device)
                
                with torch.no_grad():
                    outputs = model(**inputs)
            except Exception as e_fallback:
                tqdm.write(f"❌ Falha persistente com truncagem no arquivo {file_path.name}: {e_fallback}")
                continue

        # Processamento seguro das predições pós-inferência
        try:
            logits = outputs.logits[0, -1, :]
            pred_class, confianca, probs, token_real = extrair_confianca_e_classe(logits, tokenizer)
            
            if idx < 5 or token_real not in ["0", "1", " 0", " 1"] or tentar_com_truncagem:
                tqdm.write(f" Amostra {idx} | Ganhou: {repr(token_real)} | Probs [0]: {probs[0]:.3f}, [1]: {probs[1]:.3f} {'(PÓS-TRUNCAGEM)' if tentar_com_truncagem else ''}")

            y_true.append(gt_class)
            y_pred.append(pred_class)
            y_score.append(probs)
            
            ascii_dump_content = ascii_raw if args.dominio == "texto" else ascii_raw_dump
            filename_dump = f"pred_{idx}_pred{pred_class}_gt{gt_class}_conf{confianca:.4f}.txt"
            with open(preds_dir / filename_dump, "w", encoding="utf-8") as f_dump:
                f_dump.write(ascii_dump_content)
                
        except Exception as e_post:
            tqdm.write(f"⚠️ Erro ao processar pós-inferência de {file_path.name}: {e_post}")
            continue

    if not y_true:
        print("❌ O processo terminou sem gerar predições válidas.")
        return

    # Executa o cálculo coletando as saídas brutas do seu utils.py
    metrics_raw = compute_core_metrics(y_true, y_pred, y_score=y_score)
    
    # Formatação exata para salvar as chaves no formato padrão do seu relatório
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
    
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as jf:
        json.dump(metrics_formatada, jf, indent=4)
        
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plot_standard_confusion_matrix(cm, class_names=["SFW", "NSFW"], output_path=str(run_dir / "confusion_matrix.png"))
    
    print(f"\n✅ Avaliação concluída com sucesso no diretório: {run_dir}")
    print(json.dumps(metrics_formatada, indent=4))

if __name__ == "__main__":
    main()