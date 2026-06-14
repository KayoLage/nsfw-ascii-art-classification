# batch_sampler.py

import random
from PIL import Image
from torch.utils.data import Sampler

class ASCIISmartBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        # 1. Lê os metadados das dimensões (X, Y) de cada imagem no disco
        dimensoes = []
        print(f"Mapeando dimensões (W, H) para o Smart Batching ({len(dataset)} imagens)...")
        for caminho, _ in dataset.samples:
            with Image.open(caminho) as img:
                # img.size retorna a tupla (largura, altura) -> (X, Y)
                dimensoes.append(img.size) 
                
        # 2. Ordena os índices por Proximidade Bidimensional
        # O Python ordena tuplas elemento por elemento. 
        # Exemplo de ordenação: (32, 32) -> (32, 64) -> (64, 16) -> (64, 64)
        # Isso garante que imagens com formatos geométricos parecidos fiquem juntas.
        indices_ordenados = sorted(range(len(dataset)), key=lambda i: dimensoes[i])
        
        # 3. Quebra a lista rigidamente ordenada em subgrupos (batches)
        self.batches = [
            indices_ordenados[i : i + batch_size] 
            for i in range(0, len(indices_ordenados), batch_size)
        ]
        
    def __iter__(self):
        # 4. Embaralha apenas a ordem em que os lotes vão para a rede
        if self.shuffle:
            random.shuffle(self.batches)
            
        for batch in self.batches:
            yield batch
            
    def __len__(self):
        return len(self.batches)