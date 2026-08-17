# ResNet/data_loader.py

import os
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# Importa a função central mapeada na pasta pai
from data_augs import get_train_augmentations

# Organiza em batches e normaliza para o padrão ImageNet (mean/std)
def batch_collate(batch):
    batch_images = torch.stack([item[0] for item in batch])
    batch_labels = torch.tensor([item[1] for item in batch])
    
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    batch_images = (batch_images - mean) / std
    
    return batch_images, batch_labels


class ASCIIDataset(Dataset):
    """Dataset Wrapper otimizado integrado ao pipeline central de data_augs."""
    def __init__(self, base_dataset, is_train=False, scale=0.15, 
                 p_erase=0.2, hflip_p=0.5, vflip_p=0.5, rotate_p=0.50, crop_p=(0.5, 0.20), 
                 p_levels=0.0, p_exposure=0.0):
        self.base_dataset = base_dataset
        self.is_train = is_train
        
        # Constrói o pipeline estrutural chamando as chaves unificadas
        self.augmentations = get_train_augmentations(
            scale=scale,
            p_erase=p_erase,
            hflip_p=hflip_p,
            vflip_p=vflip_p,
            rotate_p=rotate_p,
            crop_p=crop_p,
            p_levels=p_levels,
            p_exposure=p_exposure
        )

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img_tensor, label = self.base_dataset[idx]
        if self.is_train:
            img_tensor = self.augmentations(img_tensor)
        return img_tensor, label


class ASCIIDataLoader:
    def __init__(self, data_dir, batch_size=32, num_workers=4, 
                scale=0.15, p_erase=0.2,
                 hflip_p=0.5, vflip_p=0.5, rotate_p=0.50, crop_p=(0.5, 0.20), 
                 res=224, p_levels=0.0, p_exposure=0.0):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.scale = scale
        self.p_erase = p_erase
        self.hflip_p = hflip_p
        self.vflip_p = vflip_p
        self.rotate_p = rotate_p
        self.crop_p = crop_p
        self.fixed_resolution = res
        self.p_levels = p_levels
        self.p_exposure = p_exposure
        
        # Resolução fixa agora é o comportamento padrão obrigatório
        print(f"Resolução: {res}")
        self.base_transform = transforms.Compose([
            transforms.Resize(res),
            transforms.ToTensor()
        ])

    def get_class_weights(self, split='train'):
        split_dir = os.path.join(self.data_dir, split)
        if not os.path.exists(split_dir):
            raise ValueError(f"O diretório de split '{split_dir}' não foi encontrado.")
            
        dataset_meta = datasets.ImageFolder(root=split_dir)
        targets = np.array(dataset_meta.targets)
        contagens = np.bincount(targets)
        total_amostras = len(targets)
        
        pesos_suaves = np.sqrt(total_amostras / contagens)
        pesos_suaves = pesos_suaves / np.mean(pesos_suaves)
        return torch.tensor(pesos_suaves, dtype=torch.float)

    def get_loader(self, split):
        split_dir = os.path.join(self.data_dir, split)
        if not os.path.exists(split_dir):
            raise ValueError(f"O diretório de split '{split_dir}' não foi encontrado.")

        is_train = (split == 'train')
        raw_dataset = datasets.ImageFolder(root=split_dir, transform=self.base_transform)
        
        dataset = ASCIIDataset(
            base_dataset=raw_dataset,
            is_train=is_train,
            scale=self.scale,
            p_erase=self.p_erase,
            hflip_p=self.hflip_p,
            vflip_p=self.vflip_p,
            rotate_p=self.rotate_p,
            crop_p=self.crop_p,
            p_levels=self.p_levels,
            p_exposure=self.p_exposure
        )
        
        # Carregador padrão com amostragem nativa e embaralhamento linear fixo
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=is_train,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=batch_collate
        )
        
        return loader, raw_dataset.classes