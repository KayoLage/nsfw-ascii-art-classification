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
echo "🔄 Ativando ambiente Conda 'ascii'..."
conda activate ascii

# Entra na subpasta principal
cd "finetunings"

# 🌟 FIX DO UTILS: Guarda o caminho absoluto atual de 'finetunings'.
# Mesmo mudando de pasta lá embaixo, o PYTHONPATH continua sabendo onde o utils.py está!
export PYTHONPATH=$PWD

echo "=================================================="
echo "Iniciando o pipeline de execução em lote..."
echo "=================================================="

# 1. Executando o Vit-Base
echo "[$(date +'%H:%M:%S')] 🚀 Entrando em Vit-Base/ e iniciando main.py..."
cd Vit-Base
python main.py
cd ..  # Volta para finetunings/
echo "--------------------------------------------------"

# 2. Executando o YOLO
echo "[$(date +'%H:%M:%S')] 🚀 Entrando em YOLO/ e iniciando main.py..."
cd YOLO
python main.py
cd ..  # Volta para finetunings/
echo "--------------------------------------------------"

# 3. Executando a ResNet
echo "[$(date +'%H:%M:%S')] 🚀 Entrando em ResNet/ e iniciando main.py..."
cd ResNet
python main.py
cd ..  # Volta para finetunings/
echo "--------------------------------------------------"

# 4. Executando o Longformer
echo "[$(date +'%H:%M:%S')] 🚀 Entrando em LongFormer/ e iniciando main.py..."
cd LongFormer
python main.py
cd ..  # Volta para finetunings/
echo "--------------------------------------------------"


echo "=================================================="
echo "🎉 Todos os experimentos em lote foram concluídos!"
echo "=================================================="