# LongFormer/tokenizer.py

import torch
from transformers import AutoTokenizer

class LongformerASCIITokenizer:
    """
    Usa o Tokenizer oficial do Longformer para transformar as strings em tensores.
    Mapeia espaços e quebras de linha como tokens especiais para preservar
    o alinhamento geométrico 2D da arte ASCII sem sofrer truncagem.
    """
    def __init__(self, model_name="allenai/longformer-base-4096", max_length=2048, custom_characters=None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = max_length

        # 1. Registra os tokens estruturais de espaço e quebra de linha
        special_tokens = ['[NEWLINE]', '[SPACE]']
        if custom_characters:
            special_tokens.extend(list(custom_characters))

        # 2. Injetamos tudo como tokens especiais para proteção absoluta no alinhamento
        self.tokenizer.add_special_tokens({'additional_special_tokens': special_tokens})

    def __call__(self, batch):
        texts = []
        for item in batch:
            t = item[0]
            # Preserva o alinhamento espacial substituindo por tokens atômicos
            t = t.replace(" ", " [SPACE] ")
            t = t.replace("\n", " [NEWLINE] ")
            texts.append(t)
            
        labels = [item[1] for item in batch]
        
        encoding = self.tokenizer(
            texts,
            padding=True,           
            truncation=True,        
            max_length=self.max_length,
            return_tensors="pt"     
        )
        
        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"]
        }, torch.tensor(labels)