# prepare_kfold_data.py
#
# Materializa os dados de texto e/ou imagem para os N folds da validação cruzada
# estratificada gerada por gen_data_split.gen_kfold_splits_ids().
#
# Layout de saída (tudo abaixo de data/, nada solto na raiz do repositório):
#
#   data/dataset_{N}folds/
#       dataset_txt/    pool/  fold0/ ... fold{N-1}/
#       dataset_imgs/   pool/  fold0/ ... fold{N-1}/   (+ meta.json com a resolução)
#
# Em vez de re-renderizar/copiar cada instância N vezes (uma por fold), o conteúdo
# de cada instância é escrito uma única vez em uma pool organizada só por classe
# (dataset_txt/pool/, dataset_imgs/pool/) e cada fold aponta para essa pool via
# symlink — o mesmo arquivo físico é referenciado pelos N folds, mudando apenas em
# qual pasta train/val/test ele aparece em cada fold.
#
# Os symlinks são RELATIVOS (e não absolutos), para que a árvore data/ inteira possa
# ser movida, renomeada ou copiada para outra máquina sem quebrar as referências.

import argparse
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from tqdm import tqdm

from gen_data_split import gen_kfold_splits_ids
from ascii_to_img import text_to_img_proporcional, apply_letterbox, FONTE_PATH, RESOLUCAO

CSV_INPUT = ".././data/dataset_kappa_1vote.csv"
COLUNA_TEXTO = "texto"
COLUNA_CLASSE = "classe"
COLUNA_ID = "id"

# Raiz de todos os dados materializados (relativa a prepare_data/)
DATA_DIR = "../data"


def kfold_root(n_folds):
    """data/dataset_{N}folds — raiz da validação cruzada com N folds."""
    return os.path.join(DATA_DIR, f"dataset_{n_folds}folds")


def carregar_dataset_limpo(csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=[COLUNA_TEXTO, COLUNA_CLASSE, COLUNA_ID])
    df[COLUNA_ID] = df[COLUNA_ID].astype(int)
    df[COLUNA_CLASSE] = df[COLUNA_CLASSE].astype(int)
    df = df[df[COLUNA_CLASSE].between(0, 5)].copy()
    df[COLUNA_CLASSE] = df[COLUNA_CLASSE].apply(lambda x: 1 if x > 1 else x)
    return df


def construir_pool_txt(df, pool_dir):
    if os.path.exists(pool_dir):
        print(f"Pool de texto '{pool_dir}' já existe. Nada a fazer.")
        return

    for c in ["0", "1"]:
        os.makedirs(os.path.join(pool_dir, c), exist_ok=True)

    print(f"\nRenderizando pool de textos em: {pool_dir}")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Escrevendo TXT"):
        id_real = int(row[COLUNA_ID])
        classe = str(int(row[COLUNA_CLASSE]))
        file_path = os.path.join(pool_dir, classe, f"ascii_{id_real:04d}.txt")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(str(row[COLUNA_TEXTO]))


def construir_pool_img(df, pool_dir):
    if os.path.exists(pool_dir):
        print(f"Pool de imagens '{pool_dir}' já existe. Nada a fazer.")
        return

    for c in ["0", "1"]:
        os.makedirs(os.path.join(pool_dir, c), exist_ok=True)

    print(f"\nRenderizando pool de imagens em: {pool_dir}")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Renderizando PNG"):
        img_pure = text_to_img_proporcional(row[COLUNA_TEXTO], tamanho_fonte=16)
        if img_pure is None:
            print("Execução interrompida por falta da fonte.")
            sys.exit(1)

        if RESOLUCAO is None or RESOLUCAO <= 0:
            img_final = img_pure.convert("RGB")
        else:
            img_final = apply_letterbox(img_pure, target_size=RESOLUCAO)

        id_real = int(row[COLUNA_ID])
        classe = str(int(row[COLUNA_CLASSE]))
        img_final.save(os.path.join(pool_dir, classe, f"img_{id_real:04d}.png"))


def checar_resolucao_da_pool(base_img, pool_dir):
    """
    Registra em meta.json a resolução usada para renderizar a pool de imagens e
    aborta se uma pool já existente tiver sido gerada com outra resolução (caso
    contrário, mudar RESOLUCAO em ascii_to_img.py reaproveitaria silenciosamente
    imagens no tamanho antigo, já que construir_pool_img() pula pools existentes).
    """
    meta_path = os.path.join(base_img, "meta.json")

    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            resolucao_anterior = json.load(f).get("resolucao")
        if resolucao_anterior != RESOLUCAO and os.path.exists(pool_dir):
            raise SystemExit(
                f"❌ A pool '{pool_dir}' foi renderizada em resolução {resolucao_anterior}, "
                f"mas ascii_to_img.RESOLUCAO agora é {RESOLUCAO}.\n"
                f"   Apague '{base_img}' para re-renderizar na nova resolução."
            )

    os.makedirs(base_img, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"resolucao": RESOLUCAO, "fonte": FONTE_PATH}, f, indent=4)


def linkar_folds(df, folds, fold_dir_template, pool_dir, nome_arquivo_fn):
    id_to_classe = {int(i): str(c) for i, c in zip(df[COLUNA_ID], df[COLUNA_CLASSE])}

    for k, fold in enumerate(folds):
        fold_dir = fold_dir_template.format(fold=k)
        if os.path.exists(fold_dir):
            print(f"Fold {k}: '{fold_dir}' já existe. Nada a fazer.")
            continue

        for split_atual in ["train", "val", "test"]:
            for c in ["0", "1"]:
                os.makedirs(os.path.join(fold_dir, split_atual, c), exist_ok=True)

            for id_real in fold[split_atual]:
                if id_real not in id_to_classe:
                    continue
                classe = id_to_classe[id_real]
                nome_arquivo = nome_arquivo_fn(id_real)

                origem = os.path.join(pool_dir, classe, nome_arquivo)
                destino = os.path.join(fold_dir, split_atual, classe, nome_arquivo)

                # Symlink RELATIVO: o alvo é resolvido a partir da pasta que contém
                # o link, então mover/renomear a árvore data/ (ou o próprio repositório)
                # não quebra as referências para a pool.
                alvo_relativo = os.path.relpath(
                    os.path.abspath(origem), start=os.path.abspath(os.path.dirname(destino))
                )
                os.symlink(alvo_relativo, destino)

        print(f"Fold {k}: pastas train/val/test montadas em '{fold_dir}' (symlinks -> {pool_dir}).")


def main():
    parser = argparse.ArgumentParser(description="Materializa dados por fold para a validação cruzada K-Fold.")
    parser.add_argument("--modo", choices=["txt", "img", "both"], default="both",
                        help="Quais domínios materializar (padrão: both).")
    parser.add_argument("--n-folds", type=int, default=10, help="Número de folds (padrão: 10).")
    args = parser.parse_args()

    df = carregar_dataset_limpo(CSV_INPUT)
    folds = gen_kfold_splits_ids(data_path=CSV_INPUT, n_splits=args.n_folds)

    print(f"\nTotal de instâncias pós-limpeza: {len(df)}")
    for i, f in enumerate(folds):
        print(f"  Fold {i}: Treino={len(f['train'])} | Val={len(f['val'])} | Teste={len(f['test'])}")

    raiz = kfold_root(args.n_folds)

    if args.modo in ("txt", "both"):
        base_txt = os.path.join(raiz, "dataset_txt")
        pool_txt = os.path.join(base_txt, "pool")
        construir_pool_txt(df, pool_txt)
        linkar_folds(
            df, folds,
            fold_dir_template=os.path.join(base_txt, "fold{fold}"),
            pool_dir=pool_txt,
            nome_arquivo_fn=lambda id_real: f"ascii_{id_real:04d}.txt",
        )

    if args.modo in ("img", "both"):
        base_img = os.path.join(raiz, "dataset_imgs")
        pool_img = os.path.join(base_img, "pool")

        # A resolução não aparece mais no nome da pasta, então fica registrada em
        # meta.json — e uma pool pré-existente renderizada em outra resolução é
        # detectada aqui em vez de ser silenciosamente reaproveitada.
        checar_resolucao_da_pool(base_img, pool_img)

        construir_pool_img(df, pool_img)
        linkar_folds(
            df, folds,
            fold_dir_template=os.path.join(base_img, "fold{fold}"),
            pool_dir=pool_img,
            nome_arquivo_fn=lambda id_real: f"img_{id_real:04d}.png",
        )

    print(f"\n🚀 Dados de validação cruzada materializados com sucesso em: {raiz}")


if __name__ == "__main__":
    main()
