# data_loader.py
import numpy as np
import torch
from datasets import load_dataset

def get_prepared_dataset(data_dir, processor):
    print("📂 Carregando árvore de diretórios do dataset...")
    dataset = load_dataset("imagefolder", data_dir=data_dir)

    def process_images_batch(example_batch):
        # Converte para RGB e passa pelo ViTProcessor (Redimensiona para 224x224 e normaliza)
        inputs = processor([x.convert("RGB") for x in example_batch['image']], return_tensors='pt')
        example_batch['pixel_values'] = inputs['pixel_values']
        return example_batch

    print("📦 Pré-processando as imagens para o formato do ViT no cache local...")
    prepared_ds = dataset.map(process_images_batch, batched=True, remove_columns=['image'])
    return prepared_ds

def collate_fn(batch):
    return {
        'pixel_values': torch.tensor(np.array([x['pixel_values'] for x in batch])),
        'labels': torch.tensor([x['label'] for x in batch])
    }