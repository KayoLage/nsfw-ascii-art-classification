import csv
import os

def gerar_dataset(entrada: str, saida: str = "ascii_art_dataset.csv") -> None:
    with open(entrada, newline='', encoding='utf-8-sig') as f_in:
        linhas = list(csv.DictReader(f_in))

    with open(saida, "w", newline='', encoding='utf-8') as f_out:  # "w" aqui
        writer = csv.DictWriter(f_out, fieldnames=["id", "texto"])
        writer.writeheader()

        for i, linha in enumerate(linhas):
            writer.writerow({
                "id": i,
                "texto": linha["texto"]
            })

    print(f"{len(linhas)} artes salvas em '{saida}'")

base_data_path = 'data/'
data_path = os.path.join(base_data_path, 'ascii_art_jogos.csv')
gerar_dataset(data_path)