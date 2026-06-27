# ../set_global_seed.py

import os
import random
import numpy as np
import torch


SEED_GLOBAL = 42

def set_global_seed(absolute_determinism: bool = True):
    """
    Centraliza e configura a semente aleatória para todo o ecossistema de dados.
    Garante que Python, NumPy, PyTorch e CUDA gerem resultados idênticos.
    """
    # 1. Sementes básicas de software
    random.seed(SEED_GLOBAL)
    np.random.seed(SEED_GLOBAL)
    
    # 2. Sementes de CPU e GPU do PyTorch
    torch.manual_seed(SEED_GLOBAL)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED_GLOBAL)
        torch.cuda.manual_seed_all(SEED_GLOBAL)  
        
    # 3. Controle rigoroso de algoritmos da GPU
    if absolute_determinism:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ["PYTHONHASHSEED"] = str(SEED_GLOBAL)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        
    print(f"Semente setada globalmente em: {SEED_GLOBAL}")