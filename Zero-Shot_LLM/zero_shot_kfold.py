# zero_shot_kfold.py
#
# Avalia um baseline Zero-Shot (Qwen2.5 texto ou Qwen2.5-VL visual) sobre os
# mesmos K folds usados pelos modelos treinados, produzindo métricas por fold e
# o agregado reports/test_metrics_<modelo>_cv.json — no mesmo schema que
# finetunings/*/main.py gera, para entrar direto no test_kfold.py.
#
# POR QUE ISSO CUSTA UMA ÚNICA PASSADA
# ------------------------------------
# Os K conjuntos de teste são disjuntos e a união deles é exatamente o dataset
# completo (cada instância é teste em um, e só um, fold). Além disso, um modelo
# zero-shot não treina: ele é idêntico em todos os folds. Logo, em vez de rodar
# a inferência K vezes, inferimos UMA vez sobre todas as instâncias e depois
# particionamos as predições por fold. O custo total é o de uma avaliação
# simples sobre o dataset inteiro.
#
# Nuance estatística que vale registrar no artigo: para os modelos treinados, a
# variância entre folds mistura variabilidade de amostragem do teste com
# instabilidade de treino. Para zero-shot só existe a primeira — não há treino
# para variar. É uma estimativa mais limpa, e não deve ser lida como se fosse a
# mesma quantidade dos modelos treinados.
#
# USO
#   python3 zero_shot_kfold.py --dominio texto  --model Qwen/Qwen2.5-14B-Instruct
#   python3 zero_shot_kfold.py --dominio visual --model Qwen/Qwen2.5-VL-7B-Instruct
#   python3 zero_shot_kfold.py --dominio texto --model ... --limite 50   # teste rápido

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "finetunings")))

import numpy as np

from utils import compute_core_metrics, aggregate_cv_metrics, plot_standard_confusion_matrix
from set_global_seed import set_global_seed

RAIZ = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
CACHE_KFOLD = RAIZ / "prepare_data"


def carregar_folds(n_folds, seed=0):
    """Lê o cache de folds gerado por gen_data_split.gen_kfold_splits_ids()."""
    cache = CACHE_KFOLD / f"kfold{n_folds}_seed{seed}_cache.json"
    if not cache.exists():
        sys.exit(f"❌ Cache de folds não encontrado: {cache}\n"
                 f"   Rode antes: cd prepare_data && python3 prepare_kfold_data.py --n-folds {n_folds}")
    with open(cache, "r", encoding="utf-8") as f:
        return json.load(f)["folds"]


def mapear_id_para_fold(folds):
    """id da instância -> índice do fold em que ela é TESTE (é única por construção)."""
    id_para_fold = {}
    for k, fold in enumerate(folds):
        for id_real in fold["test"]:
            id_para_fold[int(id_real)] = k
    return id_para_fold


def coletar_instancias(pool_dir, sufixo):
    """
    Varre a pool (organizada só por classe) e devolve [(id, classe, caminho)].
    A pool é a fonte certa aqui: contém cada instância exatamente uma vez.
    """
    itens = []
    for classe in ("0", "1"):
        d = Path(pool_dir) / classe
        if not d.is_dir():
            sys.exit(f"❌ Pool não encontrada: {d}\n"
                     f"   Rode antes: cd prepare_data && python3 prepare_kfold_data.py")
        for caminho in sorted(d.glob(f"*{sufixo}")):
            # nomes no formato ascii_0123.txt / img_0123.png
            id_real = int(caminho.stem.split("_")[-1])
            itens.append((id_real, int(classe), caminho))
    return itens


def main():
    parser = argparse.ArgumentParser(
        description="Avalia baseline zero-shot sobre os K folds da validação cruzada.")
    parser.add_argument("--dominio", choices=["texto", "visual"], required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--n-folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nome-modelo", type=str, default=None,
                        help="Nome usado em reports/test_metrics_<nome>_cv.json "
                             "(padrão: derivado de --model).")
    parser.add_argument("--limite", type=int, default=None,
                        help="Avalia só as N primeiras instâncias (teste de fumaça).")
    args = parser.parse_args()

    set_global_seed()

    # Import tardio: só precisamos de torch/transformers na hora de inferir, o que
    # mantém --help e os testes de estrutura utilizáveis sem as dependências pesadas.
    from LLM_test import (
        ajustar_modelo_por_dominio,
        carregar_modelo_e_processador,
        carregar_prompt_base,
        inferir_instancia,
    )

    modelo_alvo = ajustar_modelo_por_dominio(args.model, args.dominio)
    nome_modelo = args.nome_modelo or modelo_alvo.split("/")[-1]

    folds = carregar_folds(args.n_folds, args.seed)
    id_para_fold = mapear_id_para_fold(folds)

    raiz_kfold = RAIZ / "data" / f"dataset_{args.n_folds}folds"
    if args.dominio == "texto":
        itens = coletar_instancias(raiz_kfold / "dataset_txt" / "pool", ".txt")
    else:
        itens = coletar_instancias(raiz_kfold / "dataset_imgs" / "pool", ".png")

    if args.limite:
        itens = itens[:args.limite]

    print(f"🧩 {len(itens)} instâncias | {args.n_folds} folds | modelo: {modelo_alvo}")
    print(f"   Passada única: cada instância é inferida uma vez e atribuída ao seu fold de teste.")

    prompt_base = carregar_prompt_base()
    modelo, processador, tokenizador = carregar_modelo_e_processador(modelo_alvo, args.dominio)

    # --------- Inferência única sobre todas as instâncias ---------
    from tqdm import tqdm
    resultados_por_fold = {k: {"y_true": [], "y_pred": [], "y_score": []}
                           for k in range(args.n_folds)}
    ignoradas = 0
    falhas = 0

    for id_real, classe, caminho in tqdm(itens, desc="Inferindo"):
        fold = id_para_fold.get(id_real)
        if fold is None:
            ignoradas += 1
            continue

        resultado = inferir_instancia(
            modelo, processador, tokenizador, prompt_base, caminho, args.dominio
        )
        if resultado is None:
            falhas += 1
            continue

        pred_class, _confianca, probs = resultado
        resultados_por_fold[fold]["y_true"].append(classe)
        resultados_por_fold[fold]["y_pred"].append(int(pred_class))
        resultados_por_fold[fold]["y_score"].append(probs)

    if ignoradas:
        print(f"⚠️  {ignoradas} instância(s) sem fold correspondente no cache — ignoradas.")
    if falhas:
        print(f"⚠️  {falhas} instância(s) falharam na inferência — excluídas das métricas.")

    # --------- Métricas por fold, no mesmo schema dos modelos treinados ---------
    run_dir = RAIZ / "Zero-Shot_LLM" / "runs" / nome_modelo / f"runs_kfold_{args.n_folds}folds"
    run_dir.mkdir(parents=True, exist_ok=True)

    fold_metrics = []
    for k in range(args.n_folds):
        r = resultados_por_fold[k]
        if not r["y_true"]:
            print(f"⚠️  Fold {k} ficou sem instâncias — pulando.")
            continue

        core = compute_core_metrics(r["y_true"], r["y_pred"], y_score=r["y_score"])
        metricas = {
            "model_architecture": nome_modelo,
            "fold": k,
            "f1_class_0": core["sfw_f1"],
            "f1_class_1": core["nsfw_f1"],
            "f1_macro": core["f1_macro"],
            "accuracy": core["accuracy"],
            "precision_class_0": core["sfw_precision"],
            "precision_class_1": core["nsfw_precision"],
            "recall_class_0": core["sfw_recall"],
            "recall_class_1": core["nsfw_recall"],
            "roc_auc": core["roc_auc"],
        }
        fold_metrics.append(metricas)

        fold_dir = run_dir / f"fold{k}"
        fold_dir.mkdir(exist_ok=True)
        with open(fold_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metricas, f, indent=4, ensure_ascii=False)
        # Marca o fold também nos hiperparâmetros, como fazem os modelos treinados,
        # para que test_kfold.py --from-runs consiga reconstruir a partir daqui.
        with open(fold_dir / "train_hyperparameters.json", "w", encoding="utf-8") as f:
            json.dump({"modelo": nome_modelo, "fold": k, "zero_shot": True,
                       "dominio": args.dominio, "seed": args.seed}, f, indent=4)

        print(f"  fold {k}: n={len(r['y_true'])} | F1-Macro={core['f1_macro']:.4f} "
              f"| Acc={core['accuracy']:.4f}")

    if not fold_metrics:
        sys.exit("❌ Nenhum fold avaliado.")

    resumo = aggregate_cv_metrics(fold_metrics)
    resumo["run_group_dir"] = str(run_dir)

    reports_dir = RAIZ / "reports"
    reports_dir.mkdir(exist_ok=True)
    destino = reports_dir / f"test_metrics_{nome_modelo}_cv.json"
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=4, ensure_ascii=False)

    print(f"\n📊 [CV zero-shot] {nome_modelo} — {len(fold_metrics)}/{args.n_folds} folds")
    print(f"   F1-Macro: {resumo['f1_macro_mean']:.4f} ± {resumo['f1_macro_std']:.4f}")
    print(f"   Accuracy: {resumo['accuracy_mean']:.4f} ± {resumo['accuracy_std']:.4f}")
    print(f"   💾 {destino}")


if __name__ == "__main__":
    main()
