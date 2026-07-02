#!/bin/bash

# Interrompe a execução do script se qualquer comando falhar no nível do Bash
set -e

# Garante que o script principal comece na pasta onde ele mesmo está guardado (raiz do projeto)
RAIZ_PROJETO="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$RAIZ_PROJETO"

echo "=================================================="
echo "Configurando o ambiente..."
echo "=================================================="

# Carrega o atalho do comando conda e ativa o ambiente
eval "$(conda shell.bash hook)"
echo "Ativando ambiente Conda 'ascii'..."
conda activate ascii

cd "prepare_data"
python3 create_txt_data.py
python3 create_img_data.py
cd ..

# Entra na subpasta principal
cd "finetunings"

# Mesmo mudando de pasta lá embaixo, o PYTHONPATH continua sabendo onde o utils.py está!
export PYTHONPATH=$PWD

echo "=================================================="
echo "Iniciando o pipeline de execução em lote..."
echo "=================================================="

# Treina YOLO
echo "[$(date +'%H:%M:%S')] Entrando em YOLO/ e iniciando main.py..."
cd YOLO
python main.py
cd ..
echo "--------------------------------------------------"


# Treina ResNet + MobileNetV3-Large
echo "[$(date +'%H:%M:%S')] Entrando em ResNet/ e iniciando main.py..."
cd ResNet
python main.py
cd ..
echo "--------------------------------------------------"

# Treina Longformer
echo "[$(date +'%H:%M:%S')] Entrando em LongFormer/ e iniciando main.py..."
cd LongFormer
python main.py
cd ..
echo "--------------------------------------------------"


echo "=================================================="
echo "  Todos os experimentos em lote foram concluídos! "
echo "=================================================="
