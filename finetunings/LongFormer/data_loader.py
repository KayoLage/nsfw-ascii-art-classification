# data_loader.py
import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from tokenizer import LongformerASCIITokenizer


class ASCIITextDataset(Dataset):
    def __init__(self, split_dir):
        self.split_dir = split_dir
        self.samples = []
        
        self.classes = sorted([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        print(f"💾 Carregando textos de '{split_dir}' diretamente para a memória RAM...")
        for cls_name in self.classes:
            cls_dir = os.path.join(split_dir, cls_name)
            for root, _, files in os.walk(cls_dir):
                for f in files:
                    if f.endswith('.txt'):
                        file_path = os.path.join(root, f)
                        # O arquivo é lido apenas uma vez aqui na inicialização
                        with open(file_path, 'r', encoding='utf-8', errors='ignore') as open_file:
                            text_data = open_file.read()
                        self.samples.append((text_data, self.class_to_idx[cls_name]))
                        
        if len(self.samples) == 0:
            raise RuntimeError(f"Nenhum arquivo .txt encontrado em {split_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Retorna o texto e a classe direto da memória, sem tocar no HD/SSD
        return self.samples[idx]

class TokenDataLoader:
    """
    Mantivemos o nome da classe para não quebrar os imports do seu projeto,
    mas internamente ela agora gerencia os dados mapeados para o Longformer.
    """
    def __init__(self, data_dir, batch_size=32, num_workers=4, max_length=2048):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_length = max_length
        
        # Carrega o tokenizador base para ler a tabela de tokens existente
        base_tokenizer = AutoTokenizer.from_pretrained("allenai/longformer-base-4096")
        vocab_existente = base_tokenizer.get_vocab()
        
        print("Mapeando caracteres únicos do dataset para o Longformer...")
        raw_chars = self._extract_unique_characters(os.path.join(data_dir, 'train'))
        
        custom_chars = set()
        for c in raw_chars:
            if c == ' ' or c == '\n' or c == '\r' or not c.isprintable():
                continue
            if c in vocab_existente: 
                continue
            custom_chars.add(c)
            
        print(f"-> {len(custom_chars)} novos tokens (Braille) adicionados ao vocabulário do Longformer.")
        
        self.collate_fn = LongformerASCIITokenizer(
            model_name="allenai/longformer-base-4096", 
            max_length=max_length, 
            custom_characters=custom_chars
        )

    def _extract_unique_characters(self, train_dir):
        unique_chars = set()
        if not os.path.exists(train_dir):
            return unique_chars
        for root, _, files in os.walk(train_dir):
            for f in files:
                if f.endswith('.txt'):
                    with open(os.path.join(root, f), 'r', encoding='utf-8', errors='ignore') as file:
                        unique_chars.update(file.read())
        return unique_chars

    def get_loader(self, split):
        split_dir = os.path.join(self.data_dir, split)
        if not os.path.exists(split_dir):
            raise ValueError(f"O diretório de split '{split_dir}' não foi encontrado.")

        dataset = ASCIITextDataset(split_dir)
        is_train = (split == 'train')

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=is_train,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=self.collate_fn
        )
        return loader, dataset.classes