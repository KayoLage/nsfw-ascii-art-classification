#!/bin/bash
# run.sh — ponto de entrada único do pipeline: preparação de dados, treino
# (validação cruzada 10-fold OU split único 70/20/10) e seleção de modelos.
# Substitui os antigos run_full_pipeline.sh e run_cv_pipeline.sh — era
# confuso ter vários .sh soltos.
#
# USO
#   ./run.sh                              # menu interativo (pergunta modo e modelos)
#   ./run.sh cv                           # validação cruzada, todos os modelos
#   ./run.sh cv mobilenet longformer      # validação cruzada, só esses dois
#   ./run.sh split resnet                 # split único (70/20/10), só ResNet50
#   ./run.sh --skip-prep cv yolo          # sem regerar os dados/folds
#   ./run.sh --n-folds 5 cv               # k diferente (só faz sentido em cv)
#   ./run.sh --foreground cv longformer   # roda preso ao terminal (ver abaixo)
#   ./run.sh --help
#
# Por padrão o treino roda DESACOPLADO da sessão atual (setsid, sem nada
# gravado em disco): se o terminal, o SSH ou o tmux caírem, o treino continua
# rodando — foi exatamente isso que já nos custou ~2h de GPU nesta mesma
# tarefa. Sem log: acompanhe olhando os prints ao vivo com --foreground, ou
# inspecione finetunings/*/runs/ diretamente para ver quantos folds já
# terminaram (test_kfold.py --from-runs reconstrói os agregados a qualquer
# momento a partir do que já estiver em disco).
#
# Modelos aceitos, independentes entre si (mesmo os dois primeiros vivendo no
# mesmo finetunings/ResNet/main.py): resnet (só ResNet50), mobilenet (só
# MobileNetV3-Large), yolo, longformer. Selecionar um não implica o outro —
# para rodar ResNet50 e MobileNet juntos, passe as duas chaves.

set -e

RAIZ="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$RAIZ"

MODELOS_DISPONIVEIS=("resnet" "mobilenet" "yolo" "longformer")
declare -A PASTA_DO_MODELO=(
    [resnet]="ResNet" [mobilenet]="ResNet" [yolo]="YOLO" [longformer]="LongFormer"
)
declare -A DESCRICAO_DO_MODELO=(
    [resnet]="ResNet50" [mobilenet]="MobileNetV3-Large"
    [yolo]="YOLO26x-cls" [longformer]="Longformer-base"
)
# Valor de CV_SOMENTE_MODELO para cada chave — isola o modelo dentro do
# EXPERIMENTOS de finetunings/ResNet/main.py. yolo/longformer não usam isso.
declare -A FILTRO_MODELO=([resnet]="resnet50" [mobilenet]="mobilenet_v3_large")

N_FOLDS=10
PULAR_PREP=0
FOREGROUND=0
MODO=""
SELECIONADOS=()

# ============================================================
# Ajuda
# ============================================================
mostrar_ajuda() {
    cat <<EOF
Pipeline WebMedia 2026 — ASCII Art NSFW/SFW.

Uso: ./run.sh [opções] [cv|split] [modelo ...]

Modos:
  cv       Validação cruzada ${N_FOLDS}-fold estratificada (recomendado — o que vale para o artigo)
  split    Split único 70/20/10

Modelos disponíveis para cv/split (padrão: todos; independentes entre si):
EOF
    for m in "${MODELOS_DISPONIVEIS[@]}"; do
        printf "  %-12s %s\n" "$m" "${DESCRICAO_DO_MODELO[$m]}"
    done
    cat <<EOF

Opções:
  --skip-prep     Não regera os dados/folds (usa o que já está materializado)
  --n-folds N     Número de folds em modo cv (padrão: ${N_FOLDS})
  --foreground    Roda preso ao terminal, sem desacoplar (padrão: desacoplado)
  -h, --help      Mostra esta ajuda

Sem nenhum argumento, abre um menu interativo.

Exemplos:
  ./run.sh                             # menu interativo
  ./run.sh cv                          # cv, todos os modelos
  ./run.sh cv mobilenet longformer yolo   # cv, tudo exceto ResNet50
  ./run.sh split resnet mobilenet      # split único, os dois juntos
EOF
}

# ============================================================
# Argumentos
# ============================================================
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) mostrar_ajuda; exit 0 ;;
        --skip-prep) PULAR_PREP=1; shift ;;
        --n-folds) N_FOLDS="$2"; shift 2 ;;
        --foreground) FOREGROUND=1; shift ;;
        -*) echo "❌ Opção desconhecida: $1"; echo; mostrar_ajuda; exit 1 ;;
        cv|split)
            [[ -n "$MODO" ]] && { echo "❌ Modo já definido ('$MODO'); '$1' é redundante."; exit 1; }
            MODO="$1"; shift ;;
        *)
            chave="$(echo "$1" | tr '[:upper:]' '[:lower:]')"
            if [[ -z "${PASTA_DO_MODELO[$chave]:-}" ]]; then
                echo "❌ Argumento desconhecido: '$1'"
                echo "   Modos: cv, split | Modelos: ${MODELOS_DISPONIVEIS[*]}"
                exit 1
            fi
            SELECIONADOS+=("$chave"); shift ;;
    esac
done

# ============================================================
# Menu interativo (só quando nem modo nem modelo vieram na linha de comando)
# ============================================================
if [[ -z "$MODO" && ${#SELECIONADOS[@]} -eq 0 ]]; then
    echo "════════════════════════════════════════════════════"
    echo " Pipeline WebMedia 2026 — ASCII Art NSFW/SFW"
    echo "════════════════════════════════════════════════════"
    echo "1) Validação cruzada (${N_FOLDS}-fold) — recomendado"
    echo "2) Split único (70/20/10)"
    read -rp "Escolha [1-2]: " resposta
    case "$resposta" in
        1) MODO="cv" ;;
        2) MODO="split" ;;
        *) echo "❌ Opção inválida."; exit 1 ;;
    esac

    echo
    echo "Modelos disponíveis (independentes entre si):"
    i=1
    declare -A INDICE_PARA_CHAVE
    for m in "${MODELOS_DISPONIVEIS[@]}"; do
        printf "  %d) %-12s %s\n" "$i" "$m" "${DESCRICAO_DO_MODELO[$m]}"
        INDICE_PARA_CHAVE[$i]="$m"
        ((i++))
    done
    read -rp "Números separados por espaço, nomes diretos, ou Enter para todos: " escolha
    if [[ -z "$escolha" ]]; then
        SELECIONADOS=("${MODELOS_DISPONIVEIS[@]}")
    else
        for tok in $escolha; do
            if [[ -n "${INDICE_PARA_CHAVE[$tok]:-}" ]]; then
                SELECIONADOS+=("${INDICE_PARA_CHAVE[$tok]}")
            elif [[ -n "${PASTA_DO_MODELO[$tok]:-}" ]]; then
                SELECIONADOS+=("$tok")
            else
                echo "❌ '$tok' não é um número válido nem um modelo conhecido."; exit 1
            fi
        done
    fi

    read -rp "Regenerar dados/folds antes de treinar? [S/n]: " regen
    [[ "$regen" =~ ^[Nn] ]] && PULAR_PREP=1

    if [[ "$MODO" == "cv" ]]; then
        read -rp "Número de folds [${N_FOLDS}]: " nf
        [[ -n "$nf" ]] && N_FOLDS="$nf"
    fi

    read -rp "Rodar desacoplado em segundo plano (recomendado)? [S/n]: " desac
    [[ "$desac" =~ ^[Nn] ]] && FOREGROUND=1
fi

MODO="${MODO:-cv}"
if [[ ${#SELECIONADOS[@]} -eq 0 ]]; then
    SELECIONADOS=("${MODELOS_DISPONIVEIS[@]}")
fi

# ============================================================
# cv / split: monta o comando de treino e dispara
# ============================================================
echo "════════════════════════════════════════════════════"
echo " Modo: $([[ "$MODO" == "cv" ]] && echo "Validação cruzada ${N_FOLDS}-fold" || echo "Split único 70/20/10")"
echo " Modelos: ${SELECIONADOS[*]}"
echo "════════════════════════════════════════════════════"

eval "$(conda shell.bash hook)"
conda activate venv

if [[ $PULAR_PREP -eq 0 ]]; then
    cd "prepare_data"
    if [[ "$MODO" == "cv" ]]; then
        echo "Materializando os ${N_FOLDS} folds (texto + imagem)..."
        python3 prepare_kfold_data.py --modo both --n-folds "$N_FOLDS"
    else
        echo "Preparando os dados (texto + imagem)..."
        python3 create_txt_data.py
        python3 ascii_to_img.py
    fi
    cd ..
else
    echo "⏭️  --skip-prep: usando os dados/folds já materializados."
fi

cd "finetunings"
export PYTHONPATH=$PWD
export CV_N_FOLDS="$N_FOLDS"
cd ..

# Monta, num único bloco de shell, o loop de treino + análise final — o mesmo
# bloco roda em primeiro plano (--foreground) ou desacoplado (padrão).
executar_pipeline() {
    cd "$RAIZ/finetunings"
    set +e
    FALHARAM=()
    for chave in "${SELECIONADOS[@]}"; do
        pasta="${PASTA_DO_MODELO[$chave]}"
        filtro="${FILTRO_MODELO[$chave]:-}"
        echo "[$(date +'%H:%M:%S')] Entrando em ${pasta}/ (${DESCRICAO_DO_MODELO[$chave]}) e iniciando main.py..."
        (cd "$pasta" && CV_SOMENTE_MODELO="$filtro" python main.py)
        if [[ $? -ne 0 ]]; then
            echo "⚠️  ${pasta}/main.py terminou com erro — seguindo para o próximo modelo."
            FALHARAM+=("$chave")
        fi
        echo "--------------------------------------------------"
    done
    cd "$RAIZ"

    if [[ "$MODO" == "cv" ]]; then
        echo "[$(date +'%H:%M:%S')] Analisando estatisticamente os resultados dos folds..."
        python3 test_kfold.py --metric f1_macro --latex
    fi
    set -e

    echo "════════════════════════════════════════════════════"
    echo "  Concluído! Modelos rodados: ${SELECIONADOS[*]}"
    if [[ ${#FALHARAM[@]} -gt 0 ]]; then
        echo "  ⚠️  Com erro: ${FALHARAM[*]}"
    fi
    if [[ "$MODO" == "cv" ]]; then
        echo "  Resumos:   reports/test_metrics_*_cv.json"
        echo "  Análise:   reports/kfold_statistical_analysis.json"
    fi
    echo "════════════════════════════════════════════════════"
}
if [[ $FOREGROUND -eq 1 ]]; then
    executar_pipeline
else
    # Desacopla reinvocando o PRÓPRIO script (bash relê o arquivo do zero —
    # nada de serializar estado à mão) com os argumentos já resolvidos e
    # --skip-prep (o preparo, se pedido, já rodou aqui em cima) e
    # --foreground (para o filho não tentar se desacoplar de novo). Roda via
    # setsid, sem log: sobrevive à queda deste terminal/SSH/tmux; para
    # acompanhar, use --foreground ou inspecione finetunings/*/runs/.
    ARGS=("$MODO" "${SELECIONADOS[@]}" --skip-prep --foreground)
    [[ "$MODO" == "cv" ]] && ARGS+=(--n-folds "$N_FOLDS")
    nohup setsid "$RAIZ/run.sh" "${ARGS[@]}" > /dev/null 2>&1 < /dev/null &
    disown
    echo "🚀 Pipeline desacoplado rodando em segundo plano — PID $!"
    echo "   Sobrevive mesmo se este terminal, o SSH ou o tmux caírem."
fi
