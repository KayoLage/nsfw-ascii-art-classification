# batch_sampler.py

import random
import numpy as np
from PIL import Image
from torch.utils.data import Sampler

class ASCIISmartBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle=True, dynamic_jitter=0.05):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.dynamic_jitter = dynamic_jitter  # Intensidade da mistura entre épocas (0.0 para estático)
        
        self.proporcoes = []
        self.areas = []
        
        print(f"Mapeando geometrias para o Smart Batching ({len(dataset)} imagens)...")
        for caminho, _ in dataset.samples:
            with Image.open(caminho) as img:
                w, h = img.size
                self.proporcoes.append(w / h)  # Razão de aspecto (X/Y)
                self.areas.append(w * h)       # Área total para desempate
                
        self.num_amostras = len(dataset)

    def __iter__(self):
        if self.shuffle and self.dynamic_jitter > 0:
            # 1. Cria uma chave de ordenação com um leve ruído randômico por época
            # Isso faz com que imagens de tamanhos muito próximos mudem de lote entre as épocas
            chaves = [
                (prop + random.uniform(-self.dynamic_jitter, self.dynamic_jitter), area)
                for prop, area in zip(self.proporcoes, self.areas)
            ]
        else:
            chaves = list(zip(self.proporcoes, self.areas))
            
        # 2. Ordena os índices com base nas chaves da época atual
        indices_ordenados = sorted(range(self.num_amostras), key=lambda i: chaves[i])
        
        # 3. Agrupa rigidamente em lotes
        batches = [
            indices_ordenados[i : i + self.batch_size] 
            for i in range(0, self.num_amostras, self.batch_size)
        ]
        
        # 4. Embaralha a ordem de entrega dos lotes para a GPU
        if self.shuffle:
            random.shuffle(batches)
            
        for batch in batches:
            yield batch
            
    def __len__(self):
        return (self.num_amostras + self.batch_size - 1) // self.batch_size