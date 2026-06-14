# create_minibert_data.py

import os
import pandas as pd
from sklearn.model_selection import train_test_split

def prepare_ascii_data(csv_path, output_base_dir, text_column="texto", test_size=0.1, val_size=0.1, seed=42):
    print(f"Lendo o arquivo CSV de: {csv_path}...")
    
    # Carrega o CSV usando pandas
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"O arquivo {csv_path} nao foi encontrado. Verifique o caminho.")
        
    df = pd.read_csv(csv_path)
    
    # Tenta identificar a coluna de label automaticamente se nao for informada
    possible_label_cols = ["label", "classe", "class", "target"]
    label_column = None
    for col in possible_label_cols:
        if col in df.columns:
            label_column = col
            break
            
    if label_column is None:
        # Se nao achar pelos nomes comuns, assume que é a segunda coluna do CSV
        label_column = [col for col in df.columns if col != text_column][0]
        
    print(f"Colunas detectadas -> Texto: '{text_column}' | Classe: '{label_column}'")
    print(f"Total de instâncias encontradas no CSV: {len(df)}")

    # Remove possíveis linhas nulas por segurança
    df = df.dropna(subset=[text_column, label_column])
    
    # 1. Separa o bloco de Treino (80%) do bloco de Validação + Teste (20%)
    train_df, temp_df = train_test_split(
        df, 
        test_size=(test_size + val_size), 
        random_state=seed, 
        stratify=df[label_column]  # Garante a mesma proporção de classes 0 e 1 em todos os splits
    )
    
    # 2. Divide os 20% restantes igualmente entre Validação (10%) e Teste (10%)
    val_df, test_df = train_test_split(
        temp_df, 
        test_size=0.5, 
        random_state=seed, 
        stratify=temp_df[label_column]
    )
    
    splits = {
        "train": train_df,
        "val": val_df,
        "test": test_df
    }
    
    print("\nDistribuicao dos splits:")
    for split_name, split_df in splits.items():
        print(f" - {split_name.upper()}: {len(split_df)} amostras")

    print("\nSalvando arquivos .txt no formato de pastas...")
    
    # Função interna para varrer o dataframe e criar os arquivos físicos no disco
    for split_name, split_df in splits.items():
        for idx, row in split_df.iterrows():
            text_data = str(row[text_column])
            label_data = str(int(row[label_column])) # Garante que vire string '0' ou '1'
            
            # Estrutura: dataset_resnet/{train|val|test}/{0|1}/
            target_dir = os.path.join(output_base_dir, split_name, label_data)
            os.makedirs(target_dir, exist_ok=True)
            
            # Define um nome de arquivo único usando o índice original do CSV
            file_name = f"ascii_{idx}.txt"
            file_path = os.path.join(target_dir, file_name)
            
            # Grava a string pura preservando caracteres especiais e quebras de linha
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(text_data)
                
    print(f"\nSucesso! Os dados foram extraídos e organizados em '{output_base_dir}/'")

if __name__ == "__main__":
    # Configurações dos seus caminhos reais
    CSV_INPUT = ".././data/dataset_clean.csv"
    OUTPUT_DIRECTORY = "../dataset_txt"

    prepare_ascii_data(
        csv_path=CSV_INPUT,
        output_base_dir=OUTPUT_DIRECTORY,
        text_column="texto", # Sua coluna de conteúdo
        test_size=0.1,       # 10% para teste
        val_size=0.2,        # 20% para validação
        seed=42              # Mesma semente para garantir consistência
    )