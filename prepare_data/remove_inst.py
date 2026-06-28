import pandas as pd

# Lê o CSV
df = pd.read_csv("../data/dataset_kappa_final.csv")

# Remove a linha cujo id é 3545
df = df[df["id"] != 3545]

# Salva o resultado sobrescrevendo o arquivo original
df.to_csv("../data/dataset_kappa_final.csv", index=False)

print("Instância com id = 3545 removida com sucesso.")