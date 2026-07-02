import csv
import os
import sys
import glob
import argparse
import multiprocessing as mp
from rapidfuzz import fuzz

# configurações iniciais
DEFAULT_THRESHOLD = 70
DEFAULT_MAX_ROWS  = 6000
DEFAULT_WORKERS   = 14
ENCODING          = "utf-8"

def similarity_combined(a: str, b: str) -> float:
    
    #  Média ponderada de 3 métricas:
    #  ratio            (peso 2) — sensível a ordem e comprimento
    #  partial_ratio    (peso 1) — pega substrings / artes cortadas
    #  token_sort_ratio (peso 2) — ignora ordem dos tokens
    
    r  = fuzz.ratio(a, b)
    pr = fuzz.partial_ratio(a, b)
    ts = fuzz.token_sort_ratio(a, b)
    return (r * 2 + pr + ts * 2) / 5

def _worker(args):
    # Recebe um bloco de índices 'i' e compara com todos os j > i
    #Retorna set de índices j a remover

    i_indices, texts, threshold = args
    to_remove = set()

    n = len(texts)
    for i in i_indices:
        if i in to_remove:
            continue
        a = texts[i]
        for j in range(i + 1, n):
            if j in to_remove:
                continue
            score = similarity_combined(a, texts[j])
            if score >= threshold:
                to_remove.add(j)
    return to_remove


# remoção de duplicatas exatas
def remove_exact_duplicates(rows, art_column):
    seen    = {}
    keep    = []
    removed = 0
    for row in rows:
        key = row.get(art_column, "").strip()
        if key in seen:
            removed += 1
        else:
            seen[key] = True
            keep.append(row)
    return keep, removed

# remoção de conteúdos similares (por fuzzificação) em paralelo
def remove_fuzzy_duplicates(rows, art_column, threshold, max_rows, n_workers):
    subset = rows[:max_rows] if max_rows and max_rows < len(rows) else rows
    n      = len(subset)
    texts  = [r.get(art_column, "").strip() for r in subset]

    total_ops = n * (n - 1) // 2
    print(f"\n  Comparando {n:,} linhas ({total_ops:,} pares) com {n_workers} workers...\n")

    # Divide os índices 'i' entre os workers
    # Cada worker recebe um bloco contíguo de linhas i
    chunk_size = max(1, n // n_workers)
    chunks = []
    for w in range(n_workers):
        start = w * chunk_size
        end   = n if w == n_workers - 1 else start + chunk_size
        if start < n:
            chunks.append((list(range(start, end)), texts, threshold))

    # Pool de processos
    to_remove = set()
    with mp.Pool(processes=n_workers) as pool:
        for idx, partial_result in enumerate(pool.imap_unordered(_worker, chunks)):
            to_remove |= partial_result
            pct = int((idx + 1) / len(chunks) * 100)
            bar = "█" * (pct // 2) + "░" * (50 - pct // 2)
            print(f"\r  [{bar}] {pct:3d}%  |  {len(to_remove)} duplicatas fuzzy encontradas",
                  end="", flush=True)

    print()  # nova linha

    clean = [r for i, r in enumerate(subset) if i not in to_remove]

    # linhas fora do subset (além de max_rows) sempre mantidas
    if max_rows and max_rows < len(rows):
        clean += rows[max_rows:]

    return clean, len(to_remove)


# barra de progresso
def _print_bar(done, total, found):
    pct = int(done / total * 100) if total else 100
    bar = "█" * (pct // 2) + "░" * (50 - pct // 2)
    print(f"\r  [{bar}] {pct:3d}%  |  {found} duplicatas fuzzy encontradas",
          end="", flush=True)


# main
def main():
    parser = argparse.ArgumentParser(description="Remove duplicatas de ASCII Arts num CSV.")
    parser.add_argument("input", nargs="?", help="Arquivo CSV de entrada")
    parser.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD,
                        help=f"Similaridade mínima 0-100 (padrão: {DEFAULT_THRESHOLD})")
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS,
                        help=f"Máximo de linhas para análise fuzzy, 0 = todas (padrão: {DEFAULT_MAX_ROWS})")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"Número de processos paralelos (padrão: {DEFAULT_WORKERS})")
    args = parser.parse_args()

    # importar .csv automaticamente
    input_path = args.input
    if not input_path:
        csvs = glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.csv"))
        if len(csvs) == 1:
            input_path = csvs[0]
            print(f"\n  CSV detectado automaticamente: {os.path.basename(input_path)}")
        elif len(csvs) == 0:
            print("  Erro: nenhum CSV encontrado. Passe o caminho como argumento.")
            sys.exit(1)
        else:
            print("  Erro: mais de um CSV na pasta. Especifique qual usar:")
            for c in csvs:
                print(f"    {c}")
            sys.exit(1)

    if not os.path.exists(input_path):
        print(f"  Erro: arquivo não encontrado: {input_path}")
        sys.exit(1)

    # carcterização do csv
    print(f"\n{'='*62}")
    print(f"  ASCII Art Auto-Deduplicator  (robusto + multiprocessing)")
    print(f"{'='*62}")
    print(f"  Arquivo    : {os.path.basename(input_path)}")
    print(f"  Threshold  : {args.threshold}%  (média de 3 métricas combinadas)")
    print(f"  Max linhas : {args.max_rows if args.max_rows else 'todas'}")
    print(f"  Workers    : {args.workers} processos paralelos")

    with open(input_path, newline="", encoding=ENCODING, errors="replace") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    if not fieldnames:
        print("  Erro: CSV sem cabeçalho.")
        sys.exit(1)

    art_column     = fieldnames[0]
    total_original = len(rows)
    print(f"  Coluna     : '{art_column}'")
    print(f"  Total      : {total_original:,} linhas")

    # Passo 1: exatas
    print(f"\n{'─'*62}")
    print(f"  PASSO 1 — Duplicatas exatas (hash)")
    print(f"{'─'*62}")
    rows, exact_removed = remove_exact_duplicates(rows, art_column)
    print(f"  Removidas : {exact_removed:,}  →  restam {len(rows):,} linhas")

    # Passo 2: fuzzy paralelo
    print(f"\n{'─'*62}")
    print(f"  PASSO 2 — Duplicatas fuzzy (3 métricas + {args.workers} workers)")
    print(f"{'─'*62}")
    rows, fuzzy_removed = remove_fuzzy_duplicates(
        rows, art_column, args.threshold, args.max_rows, args.workers
    )

    # Resumo
    total_removed = exact_removed + fuzzy_removed
    final_count   = len(rows)

    print(f"\n{'='*62}")
    print(f"  RESULTADO FINAL")
    print(f"{'='*62}")
    print(f"  Linhas originais         : {total_original:,}")
    print(f"  Removidas (exatas)       : {exact_removed:,}")
    print(f"  Removidas (fuzzy)        : {fuzzy_removed:,}")
    print(f"  Total removido           : {total_removed:,}")
    print(f"  Linhas no CSV final      : {final_count:,}")

    # Salvando o arquivo
    base, ext = os.path.splitext(input_path)
    output_path = f"{base}_clean{ext}"

    with open(output_path, "w", newline="", encoding=ENCODING) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n Arquivo salvo: {output_path}\n")

if __name__ == "__main__":
    main()