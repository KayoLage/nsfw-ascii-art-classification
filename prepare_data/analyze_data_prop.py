"""
Conta a proporção de classes (0 e 1) no dataset estruturado em:

    ../data/dataset_txt/
        train/
            0/  -> instâncias da classe 0
            1/  -> instâncias da classe 1
        val/
            0/
            1/
        test/
            0/
            1/
"""

from pathlib import Path
from collections import OrderedDict
from typing import Optional

BASE_DIR = Path('../data/dataset_txt')
SPLITS = ['train', 'val', 'test']
CLASSES = ['0', '1']
EXTENSAO = '.txt'  # use None para contar qualquer arquivo, sem filtrar por extensão


def contar_arquivos(pasta: Path, extensao: Optional[str] = EXTENSAO) -> int:
    """Conta arquivos dentro de uma pasta (recursivo), opcionalmente filtrando por extensão."""
    if not pasta.exists():
        return 0
    if extensao:
        arquivos = [p for p in pasta.rglob(f'*{extensao}') if p.is_file()]
    else:
        arquivos = [p for p in pasta.rglob('*') if p.is_file()]
    return len(arquivos)


def main():
    if not BASE_DIR.exists():
        raise FileNotFoundError(f"Diretório base não encontrado: {BASE_DIR.resolve()}")

    contagens = OrderedDict()
    total_geral = 0
    contagem_geral_classe = {c: 0 for c in CLASSES}

    for split in SPLITS:
        split_dir = BASE_DIR / split
        contagens[split] = {}
        if not split_dir.exists():
            print(f"[AVISO] Split '{split}' não encontrado em {split_dir.resolve()}, ignorando.")
            continue

        for classe in CLASSES:
            classe_dir = split_dir / classe
            if not classe_dir.exists():
                print(f"[AVISO] Pasta da classe '{classe}' não encontrada em {classe_dir.resolve()}.")
            n = contar_arquivos(classe_dir)
            contagens[split][classe] = n
            contagem_geral_classe[classe] += n
            total_geral += n

    # --- Relatório por split ---
    print("=" * 55)
    print("PROPORÇÃO DE CLASSES POR SPLIT")
    print("=" * 55)

    for split in SPLITS:
        if split not in contagens or not contagens[split]:
            continue
        valores = contagens[split]
        total_split = sum(valores.values())
        print(f"\n[{split.upper()}] (total: {total_split} instâncias)")
        if total_split == 0:
            print("  -> Nenhuma instância encontrada.")
            continue
        for classe in CLASSES:
            n = valores.get(classe, 0)
            pct = (n / total_split * 100) if total_split > 0 else 0.0
            print(f"  Classe {classe}: {n:>6} instâncias  ({pct:5.2f}%)")

    # --- Relatório geral ---
    print("\n" + "=" * 55)
    print("PROPORÇÃO DE CLASSES NO DATASET COMPLETO")
    print("=" * 55)
    print(f"Total geral de instâncias: {total_geral}")
    for classe in CLASSES:
        n = contagem_geral_classe[classe]
        pct = (n / total_geral * 100) if total_geral > 0 else 0.0
        print(f"  Classe {classe}: {n:>6} instâncias  ({pct:5.2f}%)")

    # --- Razão de desbalanceamento (classe majoritária / minoritária) ---
    valores_classe = list(contagem_geral_classe.values())
    if total_geral > 0 and min(valores_classe) > 0:
        maior = max(valores_classe)
        menor = min(valores_classe)
        print(f"\nRazão de desbalanceamento (maioria/minoria): {maior / menor:.2f}:1")
    elif total_geral > 0:
        print("\n[AVISO] Uma das classes tem 0 instâncias — razão de desbalanceamento não calculada.")


if __name__ == '__main__':
    main()