import pandas as pd

# 1. Carregar o dataset original
path_kappa = '../data/dataset_final_kappa.csv'
df_kappa = pd.read_csv(path_kappa)

# 2. Embaralhar as instâncias de forma totalmente aleatória
# O frac=1 indica que queremos 100% dos dados embaralhados
# reset_index(drop=True) redefine os índices para irem de 0 em diante na nova ordem
df_shuffled = df_kappa.sample(frac=1).reset_index(drop=True)

# 3. Deixar em branco todas as linhas da coluna "classe"
df_shuffled['classe'] = ''

# 4. Salvar o primeiro arquivo para anotação
df_shuffled.to_csv('dataset_final_to_annotate.csv', index=False)
print("Arquivo 'dataset_final_to_annotate.csv' gerado com sucesso!")

# 5. Carregar o dataset TABAJARAS
path_tabajaras = 'dataset_TABAJARAS.csv'
df_tabajaras = pd.read_csv(path_tabajaras)

# 6. Extrair a lista de IDs a serem removidos
# Certifique-se de que o nome da coluna de ID em ambos os arquivos seja exatamente "id"
ids_remover = df_tabajaras['id']

# 7. Filtrar o dataset para RETIRAR as linhas que contêm os IDs do TABAJARAS
# O símbolo ~ funciona como uma negação (onde o ID NÃO está na lista)
df_less = df_shuffled[~df_shuffled['id'].isin(ids_remover)].reset_index(drop=True)

# 8. Salvar o segundo arquivo (já embaralhado, sem a coluna classe e sem os IDs do TABAJARAS)
df_less.to_csv('dataset_final_to_annotate_less.csv', index=False)
print("Arquivo 'dataset_final_to_annotate_less.csv' gerado com sucesso!")