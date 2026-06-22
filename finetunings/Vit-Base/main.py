# main.py

import os
import sys

# Garante que o Python encontre o utils.py localizado na pasta pai (finetunings/)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from train import run_training
from test import run_test_evaluation

MODEL_NAME = "AdamCodd/vit-base-nsfw-detector"
DATA_DIR_DEFAULT = "../../dataset_vitb_res384"

if __name__ == "__main__":
    print("============================================================")
    print("🤖 PIPELINE INTEGRADO: OPTUNA -> TREINO LONGO -> TESTE VISUAL")
    print("============================================================")
    
    if not os.path.exists(DATA_DIR_DEFAULT):
        print(f"❌ Caminho do Dataset ({DATA_DIR_DEFAULT}) não encontrado. Abortando.")
        exit(1)
        
    # O seu train.py executa e devolve os caminhos exatos das pastas criadas
    pasta_da_run, pasta_do_melhor_modelo = run_training(
        data_dir=DATA_DIR_DEFAULT,
        model_name=MODEL_NAME,
        
        epochs=150,                  # Máximo de épocas do modelo campeão
        early_stopping_payout=40,    # Paciência do modelo campeão
        
        trial_epochs=20,             # Limite de cada tentativa do Optuna
        trial_early_stopping=5,     # Paciência curta do Optuna
        
        unfreeze_blocks=2,           # Blocos abertos no backbone do ViT
        n_trials=10                  # Quantidade de testes bayesianos
    )
    

    # Conectamos as saídas do treino diretamente na entrada do teste
    f1_macro_teste = run_test_evaluation(
        model_path=pasta_do_melhor_modelo,  # Carrega os pesos salvos em 'best_f1_ep{N}'
        output_dir=pasta_da_run,            # Salva os PNGs e relatórios dentro da pasta da run
        data_dir=DATA_DIR_DEFAULT
    )
    
    print("\n" + "=" * 80)
    print("🏁 PIPELINE CONCLUÍDO COM SUCESSO!")
    print(f"📸 Imagens preditas salvas em: {pasta_da_run}/predicted_images/")
    print(f"📊 F1-Macro Final no Conjunto de Teste: {f1_macro_teste:.4f}")
    print("=" * 80)