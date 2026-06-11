import csv
import os

def preview_csv(caminho_csv: str) -> None:
    with open(caminho_csv, newline='', encoding='utf-8-sig') as f:
        linhas = list(csv.DictReader(f))

    if not linhas:
        print("CSV vazio!")
        return

    def imprimir_linha(linha):
        print(f"id: {linha['id']}")
        print(f"texto:")
        print(linha["texto"])
        print("-" * 60)

    for linha in linhas[:5]:
        imprimir_linha(linha)

    print("\n...\n")

    imprimir_linha(linhas[-1])


base_data_path = 'data/'
data_path = os.path.join(base_data_path, 'ascii_art_dataset.csv')

preview_csv(data_path)