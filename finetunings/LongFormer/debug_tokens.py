# debug_tokens.py
import torch
import os
from data_loader import TokenDataLoader

if __name__ == "__main__":
    DATASET_PATH = '../../dataset_txt'
    BATCH_SIZE = 4
    MAX_SEQUENCE_LENGTH = 4096       

    print("Inicializando o SEU DataLoader real...")
    loader = TokenDataLoader(
        DATASET_PATH, 
        batch_size=BATCH_SIZE, 
        num_workers=0, 
        max_length=MAX_SEQUENCE_LENGTH
    )
    
    # Acessa o dataset e o tokenizador real do seu projeto
    train_loader, train_classes = loader.get_loader('train')
    dataset_real = train_loader.dataset
    native_tokenizer = loader.collate_fn.tokenizer
    
    print("\n" + "="*60)
    print("DEBUG DO PIPELINE REAL DE TREINO (SUAS CLASSES)")
    print("="*60)
    print(f"-> Tamanho total do vocabulário: {len(native_tokenizer)}")
    
    # Pegamos a primeiríssima amostra mapeada no dataset antes do shuffle do lote
    caminho_arquivo_real, label_idx = dataset_real.samples[0]
    classe_nome = train_classes[label_idx]
    
    print(f"\n📁 ARQUIVO DETECTADO: {caminho_arquivo_real}")
    print(f"▶️ CLASSE REAL DO ARQUIVO: {classe_nome}")
    
    # Ler o conteúdo original para printar na tela
    with open(caminho_arquivo_real, 'r', encoding='utf-8', errors='ignore') as f:
        conteudo_original = f.read()
        
    print("\n--- ARTE ASCII TEXTUAL ORIGINAL (COMO ESTÁ NO DISCO) ---")
    print(conteudo_original)
    print("-" * 60)

    # Simula a passagem exata pelo seu pipeline geométrico
    texto_processado = conteudo_original.replace(" ", " [SPACE] ").replace("\n", " [NEWLINE] ")
    encoding = native_tokenizer(texto_processado, truncation=True, max_length=MAX_SEQUENCE_LENGTH)
    sample_ids = encoding["input_ids"]
    
    n_tokens_to_print = 150
    print(f"🔥 TOKENS GERADOS CONCRETAMENTE PARA ESTA ARTE ASCII: {len(sample_ids)}")
    print(f"\n--- MAPEAMENTO DOS PRIMEIROS {n_tokens_to_print} TOKENS DO SEU MODELO ---")
    
    for i, idx in enumerate(sample_ids[:n_tokens_to_print]):
        token_string = native_tokenizer.decode([idx]).replace(" ", "")
        print(f"  Pos {i:02d} | ID: {idx:<6} -> Token: '{token_string}'")
        
    if len(sample_ids) > 60:
        print("  ... (Truncado para não inundar a tela) ...")
    print("="*60)