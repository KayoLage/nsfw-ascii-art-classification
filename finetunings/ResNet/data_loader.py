import os
import random
import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from batch_sampler import ASCIISmartBatchSampler

def variable_resolution_collate(batch):
    """
    Intercepta o lote, encontra a maior dimensão presente entre as imagens 
    DESTE lote específico, limita pelo CAPPED_SIZE (1280), e redimensiona todas 
    as imagens do lote proporcionalmente para essa resolução máxima do lote.
    Em seguida, aplica o letterbox centralizado múltiplo de 32.
    """
    images = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    
    CAPPED_SIZE = 1280
    
    # 1. Descobre dinamicamente a maior dimensão (H ou W) presente NESTE lote
    batch_max_dim = max(max(img.shape[1], img.shape[2]) for img in images)
    
    # 2. Define a resolução alvo deste lote, respeitando o teto de 1280
    batch_target_size = min(batch_max_dim, CAPPED_SIZE)
    
    processed_images = []
    for img in images:
        h, w = img.shape[1], img.shape[2]
        
        # 3. Redimensiona a imagem para que seu MAIOR lado case com a resolução do lote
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
            
    # 4. Encontra o envelope final (teto) após o redimensionamento uniforme
    max_h = max(img.shape[1] for img in processed_images)
    max_w = max(img.shape[2] for img in processed_images)
    
    # Garante que as dimensões finais do lote sejam múltiplos de 32
    max_h = ((max_h + 31) // 32) * 32
    max_w = ((max_w + 31) // 32) * 32
    
    padded_images = []
    for img in processed_images:
        pad_h = max_h - img.shape[1]
        pad_w = max_w - img.shape[2]
        
        # Letterbox centralizado simétrico
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        
        img_padded = F.pad(
            img, 
            (pad_left, pad_right, pad_top, pad_bottom), 
            mode='constant', 
            value=0
        )
        padded_images.append(img_padded)
        
    return torch.stack(padded_images), torch.tensor(labels)


class ASCIINegative(object):
    """Aplica a inversão matemática de contraste pura (0.0 vira 1.0 e vice-versa)."""
    def __call__(self, img_tensor):
        return 1.0 - img_tensor


class ASCIIRandomCrop(object):
    """Recorta a imagem mantendo entre min_scale e 100% da resolução original sem deformar."""
    def __init__(self, min_scale=0.90):
        self.min_scale = min_scale  

    def __call__(self, img_tensor):
        c, h, w = img_tensor.shape
        if h < 32 or w < 32:
            return img_tensor

        scale_h = random.uniform(self.min_scale, 1.0)
        scale_w = random.uniform(self.min_scale, 1.0)
        
        new_h = int(h * scale_h)
        new_w = int(w * scale_w)
        
        top = torch.randint(0, h - new_h + 1, (1,)).item()
        left = torch.randint(0, w - new_w + 1, (1,)).item()
        
        return img_tensor[:, top:top+new_h, left:left+new_w]


class ASCIIDataset(Dataset):
    """
    Dataset Wrapper padrão. Aplica as mesmas transformações geométricas e
    de textura para todas as imagens de treino, independente da classe.
    """
    def __init__(self, base_dataset, is_train=False, p_negative=0.3, p_crop=0.3, min_scale_crop=0.90):
        self.base_dataset = base_dataset
        self.is_train = is_train
        self.p_negative = p_negative
        self.p_crop = p_crop
        
        self.negative_fn = ASCIINegative()
        self.crop_fn = ASCIIRandomCrop(min_scale=min_scale_crop)
        
        self.geo_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomChoice([
                transforms.RandomRotation(degrees=(0, 0)),
                transforms.RandomRotation(degrees=(180, 180)) 
            ]),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05))
        ])

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img_tensor, label = self.base_dataset[idx]
        
        if self.is_train:
            img_tensor = self.geo_transform(img_tensor)
            
            if torch.rand(1).item() <= self.p_negative:
                img_tensor = self.negative_fn(img_tensor)
                
            if torch.rand(1).item() <= self.p_crop:
                img_tensor = self.crop_fn(img_tensor)
                
        return img_tensor, label


class ASCIIDataLoader:
    def __init__(self, data_dir, batch_size=32, num_workers=4, 
                 dynamic_jitter=0.05, p_negative=0.3, p_crop=0.3, min_scale_crop=0.90):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.dynamic_jitter = dynamic_jitter
        self.p_negative = p_negative
        self.p_crop = p_crop
        self.min_scale_crop = min_scale_crop
        
        self.base_transform = transforms.Compose([
            transforms.ToTensor(),
        ])

    def get_class_weights(self, split='train'):
        """Calcula os pesos das classes suavizados pela raiz quadrada."""
        split_dir = os.path.join(self.data_dir, split)
        if not os.path.exists(split_dir):
            raise ValueError(f"O diretório de split '{split_dir}' não foi encontrado.")
            
        dataset_meta = datasets.ImageFolder(root=split_dir)
        targets = np.array(dataset_meta.targets)
        
        contagens = np.bincount(targets)
        total_amostras = len(targets)
        
        # Suavização por Raiz Quadrada para conter picos na loss de validação
        pesos_suaves = np.sqrt(total_amostras / contagens)
        
        # Normalização matemática para manter a média dos pesos estável em 1.0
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
            p_negative=self.p_negative,
            p_crop=self.p_crop,
            min_scale_crop=self.min_scale_crop
        )
        
        # Ativa o jitter dinâmico apenas se for o split de treino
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