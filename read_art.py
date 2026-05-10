import os
import csv
import random

def imprimir_ascii_art(caminho_csv: str, indice: int = None) -> None:
    with open(caminho_csv, newline='', encoding='utf-8-sig') as f:
        linhas = list(csv.DictReader(f))

    if not linhas:
        print("CSV vazio!")
        return

    if indice is None:
        linha = random.choice(linhas)
    else:
        if indice >= len(linhas):
            print(f"Índice {indice} fora do range (0 a {len(linhas) - 1}).")
            return
        linha = linhas[indice]

    print(linha["texto"])

base_data_path = 'data/'
data_path = os.path.join(base_data_path, 'ascii_art_dataset.csv')

imprimir_ascii_art(data_path, indice=0) # primeira