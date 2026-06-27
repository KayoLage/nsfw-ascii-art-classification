# ../data_augs.py

import random
import torch
import torchvision.transforms as T
from torchvision.transforms import functional as TF
from ultralytics.data.dataset import ClassificationDataset

# ==============================================================================
# 1. TRANSFORMAÇÕES HÍBRIDAS COMPARTILHADAS (SUPORTAM PIL E TENSOR)
# ==============================================================================

class RandomExposure:
    """Simula variação de exposição (ganho linear do Paint.NET).
    Range ajustado para um mínimo seguro de 0.5 para evitar o desaparecimento de traços finos.
    """
    def __init__(self, p: float = 0.3, range_exp: tuple = (0.5, 1.5)): # 🟢 Mínimo corrigido para 0.5 (Seguro)
        self.p = p
        self.range_exp = range_exp

    def __call__(self, img):
        if random.random() < self.p:
            is_pil = not isinstance(img, torch.Tensor)
            if is_pil:
                img = TF.to_tensor(img)
            
            factor = random.uniform(self.range_exp[0], self.range_exp[1])
            img = img * factor
            img = torch.clamp(img, 0.0, 1.0)
            
            if is_pil:
                img = TF.to_pil_image(img)
        return img


class RandomLevels:
    """Simula a 'Correção de Níveis' do Paint.NET (image_80611d.jpg).
    Possui uma salvaguarda baseada no valor máximo do Tensor para impedir apagões completos.
    """
    def __init__(self, p: float = 0.3, max_black_clip: float = 0.40, min_white_clip: float = 0.40):
        self.p = p
        self.max_black_clip = max_black_clip  
        self.min_white_clip = min_white_clip  

    def __call__(self, img):
        if random.random() < self.p:
            is_pil = not isinstance(img, torch.Tensor)
            if is_pil:
                img = TF.to_tensor(img)
            
            # 🟢 SALVAGUARDA ADAPTATIVA: Captura o brilho real mais alto presente na imagem atual
            img_max = img.max().item()
            
            # O pino de preto (b) nunca pode passar de metade do brilho máximo da imagem
            # Isso impede matematicamente que o texto seja engolido pelo fundo preto
            high_b = min(self.max_black_clip, img_max * 0.5)
            high_b = max(0.01, high_b) # Previne inconsistências se a imagem for originalmente escura
            
            b = random.uniform(0.0, high_b)
            w = random.uniform(self.min_white_clip, 1.0)
            
            # Garante que o pino de branco fique confortavelmente acima do pino de preto
            if w <= b:
                w = b + 0.10
            
            # Aplica o remapeamento linear de contraste do histograma
            img = (img - b) / (w - b)
            img = torch.clamp(img, 0.0, 1.0)
            
            if is_pil:
                img = TF.to_pil_image(img)
        return img


class RandomGrayscaleErasing:
    """Aplica Random Erasing preenchendo com qualquer tom do intervalo (Preto, Cinzas ou Branco)."""
    def __init__(self, p: float = 0.2):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            is_pil = not isinstance(img, torch.Tensor)
            if is_pil:
                img = TF.to_tensor(img)
            
            val = random.uniform(0.0, 1.0)
            eraser = T.RandomErasing(p=1.0, scale=(0.02, 0.10), ratio=(0.3, 3.3), value=val)
            img = eraser(img)
            
            if is_pil:
                img = TF.to_pil_image(img)
        return img


class RandomRotate90:
    """Rotaciona a imagem em múltiplos de 90° (90, 180 ou 270) com probabilidade p."""
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            angle = random.choice([90, 180, 270])
            img = TF.rotate(img, angle)
        return img


class VariableRandomResizedCrop:
    """Aplica o RandomResizedCrop preservando a resolução dinâmica original da imagem."""
    def __init__(self, p: float = 0.5, intensity: float = 0.20):
        self.p = p
        self.intensity = intensity

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        
        is_pil = not isinstance(img, torch.Tensor)
        h, w = (img.height, img.width) if is_pil else (img.shape[1], img.shape[2])
        
        scale_min = max(0.01, 1.0 - self.intensity)
        cropper = T.RandomResizedCrop(
            size=(h, w), 
            scale=(scale_min, 1.00), 
            ratio=(0.95, 1.05),
            interpolation=T.InterpolationMode.BILINEAR
        )
        return cropper(img)


# ==============================================================================
# 2. CONECTOR EXCLUSIVO DO ECOSSISTEMA YOLO
# ==============================================================================

class AugmentedClassificationDataset(ClassificationDataset):
    """ClassificationDataset padrão do Ultralytics abastecido pelas transformações unificadas."""
    rotate_p = 0.0
    crop_p = (0.0, 0.0)     
    erasing_p = 0.0         
    levels_p = 0.0
    exposure_p = 0.0  

    def __init__(self, root, args, augment=False, prefix=""):
        super().__init__(root, args, augment, prefix)
        
        if augment and self.torch_transforms is not None:
            novas_transforms = []
            
            if self.rotate_p > 0:
                novas_transforms.append(RandomRotate90(p=self.rotate_p))
                
            if isinstance(self.crop_p, (tuple, list)) and self.crop_p[0] > 0:
                novas_transforms.append(VariableRandomResizedCrop(p=self.crop_p[0], intensity=self.crop_p[1]))
            
            if self.exposure_p > 0:
                novas_transforms.append(RandomExposure(p=self.exposure_p))
                
            if self.levels_p > 0:
                novas_transforms.append(RandomLevels(p=self.levels_p))
            
            if self.erasing_p > 0:
                novas_transforms.append(RandomGrayscaleErasing(p=self.erasing_p))
            
            if novas_transforms:
                self.torch_transforms = T.Compose(novas_transforms + list(self.torch_transforms.transforms))


# ==============================================================================
# 3. CONECTOR EXCLUSIVO DO PIPELINE RESNET / MOBILENET
# ==============================================================================

def get_train_augmentations(translate=0.1, scale=0.15, p_erase=0.2, 
                            hflip_p=0.5, vflip_p=0.5, rotate_p=0.5, crop_p=(0.5, 0.20), 
                            p_levels=0.0, p_exposure=0.0): 
    """Monta a pipeline de treino da ResNet colhendo as mesmas classes usadas no YOLO."""
    transforms_list = []

    # Geométricas
    transforms_list.append(T.RandomHorizontalFlip(p=hflip_p))
    transforms_list.append(T.RandomVerticalFlip(p=vflip_p))

    if rotate_p > 0:
        transforms_list.append(RandomRotate90(p=rotate_p))

    p_crop, intensity_crop = crop_p if isinstance(crop_p, (tuple, list)) else (crop_p, 0.10)
    if p_crop > 0:
        transforms_list.append(VariableRandomResizedCrop(p=p_crop, intensity=intensity_crop))

    scale_range = scale if isinstance(scale, (tuple, list)) else ((1.0 - scale, 1.0 + scale) if scale > 0 else None)
    translate_range = translate if isinstance(translate, (tuple, list)) else ((translate, translate) if translate > 0 else None)
    if translate_range is not None or scale_range is not None:
        transforms_list.append(T.RandomAffine(degrees=0, translate=translate_range, scale=scale_range))

    # Intensidade Lumínica Combinada Segura
    if p_exposure > 0:
        transforms_list.append(RandomExposure(p=p_exposure))
        
    if p_levels > 0:
        transforms_list.append(RandomLevels(p=p_levels))

    # Remoção Regional
    if p_erase > 0:
        transforms_list.append(RandomGrayscaleErasing(p=p_erase))
        
    return T.Compose(transforms_list)