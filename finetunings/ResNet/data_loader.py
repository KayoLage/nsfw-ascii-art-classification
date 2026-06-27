# ResNet/data_loader.py

import os
import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from batch_sampler import ASCIISmartBatchSampler

# Importa a função central mapeada na pasta pai
from data_augs import get_train_augmentations

def variable_resolution_collate(batch):
    images = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    
    CAPPED_SIZE = 1280
    batch_max_dim = max(max(img.shape[1], img.shape[2]) for img in images)
    batch_target_size = min(batch_max_dim, CAPPED_SIZE)
    
    processed_images = []
    for img in images:
        h, w = img.shape[1], img.shape[2]
        scale = batch_target_size / max(h, w)
        new_h = int(h * scale)
        new_w = int(w * scale)
        
        img_resized = F.interpolate(
            img.unsqueeze(0), 
            size=(new_h, new_w), 
            mode='bilinear', 
            align_corners=False
        ).squeeze(0)
        processed_images.append(img_resized)
            
    max_h = max(img.shape[1] for img in processed_images)
    max_w = max(img.shape[2] for img in processed_images)
    
    max_h = ((max_h + 31) // 32) * 32
    max_w = ((max_w + 31) // 32) * 32
    
    padded_images = []
    for img in processed_images:
        pad_h = max_h - img.shape[1]
        pad_w = max_w - img.shape[2]
        
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        
        img_padded = F.pad(
            img, 
            (pad_left, pad_right, pad_top, pad_bottom), 
            mode='constant', 
            value=0  # Mantém o fundo preto perfeito em [0, 1]
        )
        padded_images.append(img_padded)
        
    # CASO 1: Normalização em lote para Resolução Variável (Pós-Padding)
    batch_images = torch.stack(padded_images)
    batch_labels = torch.tensor(labels)
    
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    batch_images = (batch_images - mean) / std
    
    return batch_images, batch_labels


# CASO 2: Collate customizado para aplicar a normalização no caminho de Resolução Fixa
def fixed_resolution_collate(batch):
    batch_images = torch.stack([item[0] for item in batch])
    batch_labels = torch.tensor([item[1] for item in batch])
    
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    batch_images = (batch_images - mean) / std
    
    return batch_images, batch_labels


class ASCIIDataset(Dataset):
    """Dataset Wrapper otimizado integrado ao pipeline central de data_augs."""
    def __init__(self, base_dataset, is_train=False, translate=0.1, scale=0.15, 
                 p_erase=0.2, hflip_p=0.5, vflip_p=0.5, rotate_p=0.50, crop_p=(0.5, 0.20), 
                 p_levels=0.0, p_exposure=0.0):
        self.base_dataset = base_dataset
        self.is_train = is_train
        
        # Constrói o pipeline estrutural chamando as chaves unificadas
        self.augmentations = get_train_augmentations(
            translate=translate,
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
                 dynamic_jitter=0.05, translate=0.1, scale=0.15, p_erase=0.2,
                 hflip_p=0.5, vflip_p=0.5, rotate_p=0.50, crop_p=(0.5, 0.20), 
                 fixed_resolution=None, p_levels=0.0, p_exposure=0.0):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.dynamic_jitter = dynamic_jitter
        self.translate = translate
        self.scale = scale
        self.p_erase = p_erase
        self.hflip_p = hflip_p
        self.vflip_p = vflip_p
        self.rotate_p = rotate_p
        self.crop_p = crop_p
        self.fixed_resolution = fixed_resolution
        self.p_levels = p_levels
        self.p_exposure = p_exposure
        
        transform_list = []
        if fixed_resolution is not None:
            print(f"📏 Modo Resolução Fixa Ativado Estruturalmente: {fixed_resolution}")
            transform_list.append(transforms.Resize(fixed_resolution))
            
        transform_list.append(transforms.ToTensor())
        self.base_transform = transforms.Compose(transform_list)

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
            translate=self.translate,
            scale=self.scale,
            p_erase=self.p_erase,
            hflip_p=self.hflip_p,
            vflip_p=self.vflip_p,
            rotate_p=self.rotate_p,
            crop_p=self.crop_p,
            p_levels=self.p_levels,
            p_exposure=self.p_exposure
        )
        
        if self.fixed_resolution is not None:
            loader = DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=is_train,
                num_workers=self.num_workers,
                pin_memory=True,
                collate_fn=fixed_resolution_collate
            )
        else:
            smart_sampler = ASCIISmartBatchSampler(
                dataset=raw_dataset, 
                batch_size=self.batch_size, 
                shuffle=is_train,
                dynamic_jitter=self.dynamic_jitter if is_train else 0.0
            )

            loader = DataLoader(
                dataset,
                batch_sampler=smart_sampler,
                num_workers=self.num_workers,
                pin_memory=True,
                collate_fn=variable_resolution_collate  
            )
        
        return loader, raw_dataset.classes