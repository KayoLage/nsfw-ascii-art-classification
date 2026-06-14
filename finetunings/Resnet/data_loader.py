# data_loader.py

import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from finetunings.Resnet.batch_sampler import ASCIISmartBatchSampler

def variable_resolution_collate(batch):
    """
    Intercipita o lote gerado pelo Sampler.
    Garante que todas as imagens DENTRO DO MESMO LOTE tenham o mesmo formato,
    aplicando um preenchimento (padding) preto até a dimensão da maior imagem do grupo.
    """
    # batch é uma lista de tuplas vinda do dataset: [(imagem_tensor, label), ...]
    images = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    
    # Encontra os limites máximos (H, W) apresentados exclusivamente neste lote
    max_h = max(img.shape[1] for img in images)
    max_w = max(img.shape[2] for img in images)
    
    padded_images = []
    for img in images:
        # Calcula a diferença de pixels necessária para alcançar o teto do lote
        pad_h = max_h - img.shape[1]
        pad_w = max_w - img.shape[2]
        
        # F.pad preenche as bordas. Ordem dos argumentos: (Esquerda, Direita, Cima, Baixo)
        # Colocamos o padding estritamente à direita e abaixo para manter o ASCII fixo no canto (0,0)
        img_padded = F.pad(img, (0, pad_w, 0, pad_h), mode='constant', value=0)
        padded_images.append(img_padded)
        
    # Empilha as matrizes agora idênticas e converte os labels para tensores numéricos
    return torch.stack(padded_images), torch.tensor(labels)


class ASCIIDataLoader:
    def __init__(self, data_dir, batch_size=32, num_workers=4):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        # Mantemos as dimensões originais da Unifont intocadas (sem Resize)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
        ])

    def get_loader(self, split):
        """
        Retorna o DataLoader configurado e as classes mapeadas para o split selecionado.
        split: 'train', 'val' ou 'test'
        """
        split_dir = os.path.join(self.data_dir, split)
        if not os.path.exists(split_dir):
            raise ValueError(f"O diretório de split '{split_dir}' não foi encontrado.")

        # O ImageFolder lê a estrutura de subpastas (0/, 1/) dinamicamente
        dataset = datasets.ImageFolder(root=split_dir, transform=self.transform)
        
        # O shuffle do lote completo só deve acontecer no treinamento
        is_train = (split == 'train')
        
        # USO CORRETO: Instancia o sampler inteligente criado no outro arquivo
        smart_sampler = ASCIISmartBatchSampler(
            dataset=dataset, 
            batch_size=self.batch_size, 
            shuffle=is_train
        )

        # Configuração do DataLoader usando o batch_sampler customizado
        loader = DataLoader(
            dataset,
            batch_sampler=smart_sampler,  # Controla o tamanho do lote e o embaralhamento
            num_workers=self.num_workers,
            pin_memory=True,              # Otimiza o envio dos tensores para a VRAM da GPU
            collate_fn=variable_resolution_collate  # Equaliza as matrizes do lote sob demanda
        )
        
        return loader, dataset.classes