#!/bin/bash
# Painel de status da validação cruzada: qual etapa (modelo), qual fold, qual
# época — extraído do log unificado sem o ruído das barras de progresso.
#
# USO
#   ./status.sh              # uma leitura
#   watch -n 5 ./status.sh   # atualiza sozinho a cada 5s

RAIZ="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
LOG="$RAIZ/reports/cv_restante.log"

if [[ ! -f "$LOG" ]]; then
    echo "❌ $LOG não existe ainda."
    exit 1
fi

# Só as últimas ~2MB importam para o status atual — limita a leitura para o
# script continuar rápido mesmo depois de várias horas de log acumulado (as
# barras de progresso do tqdm/rich engordam o arquivo rápido). Remove também os
# códigos ANSI (cor/formatação do Ultralytics e do rich) para as regexes
# funcionarem igual em qualquer arquitetura.
LIMPO=$(tail -c 2000000 "$LOG" | sed -r 's/\x1b\[[0-9;]*[a-zA-Z]//g')

ultima() {
    # Última ocorrência de um padrão, no formato "numero_da_linha:texto".
    grep -noE "$1" <<< "$LIMPO" | tail -1
}

numero_da() { echo "${1%%:*}"; }   # extrai só o nº de linha de "N:texto"
texto_de()  { echo "${1#*:}"; }    # extrai só o texto de "N:texto"

# ---------------- 1. Qual arquitetura está ATIVA agora ----------------
# Comparamos sinais que se repetem A CADA ÉPOCA/PASSO (não marcadores que
# imprimem uma vez só, como "Entrando em X/" ou o aviso da fila) — assim a
# etapa detectada reflete o que está rodando NESTE momento, não qual processo
# começou primeiro.
ATIV_LONGFORMER="$(ultima '\[Época [0-9]+\] [^|]*\| Train Loss: [0-9.]+ \| Val F1-Macro: [0-9.]+ \| Val Recall C1: [0-9.]+')"
ATIV_RESNET="$(ultima '\-\-\- Época [0-9]+ \-\-\-')"
ATIV_YOLO="$(ultima '^ *[0-9]+/[0-9]+ +[0-9.]+G +[0-9.]+ +[0-9]+ +[0-9]+')"
ATIV_QWEN="$(ultima 'Inferindo: +[0-9]+%\|[^|]*\| [0-9]+/[0-9]+')"

melhor_linha=-1
ETAPA_ATUAL="idle"
for par in "longformer:$ATIV_LONGFORMER" "resnet_familia:$ATIV_RESNET" "yolo:$ATIV_YOLO" "qwen:$ATIV_QWEN"; do
    nome="${par%%:*}"; v="${par#*:}"
    [[ -z "$v" ]] && continue
    n=$(numero_da "$v")
    if (( n > melhor_linha )); then
        melhor_linha=$n
        ETAPA_ATUAL="$nome"
    fi
done

# Se nada com sinal de época/passo apareceu ainda, usa os marcadores de
# transição (que só imprimem uma vez) como fallback grosseiro.
if [[ "$ETAPA_ATUAL" == "idle" ]]; then
    FILA="$(ultima '\[fila\] Aguardando')"
    ENTROU="$(ultima 'Entrando em [A-Za-z]+/')"
    if [[ -n "$FILA" || -n "$ENTROU" ]]; then
        if [[ -n "$FILA" ]] && { [[ -z "$ENTROU" ]] || (( $(numero_da "$FILA") > $(numero_da "$ENTROU") )); }; then
            ROTULO="⏳ Aguardando etapa anterior terminar"
        else
            ROTULO="🚀 Iniciando $(texto_de "$ENTROU")"
        fi
    else
        ROTULO="desconhecida — nada rodou ainda?"
    fi
else
    case "$ETAPA_ATUAL" in
        longformer) ROTULO="🟦 Longformer-base" ;;
        yolo)       ROTULO="🟨 YOLO26x-cls" ;;
        qwen)       ROTULO="🟩 Qwen2.5-7B-Instruct (zero-shot)" ;;
        resnet_familia)
            # Desambigua ResNet50 x MobileNet pelo último "MODELO: X" impresso
            # no início de cada fold — o mais recente antes da época atual.
            R="$(ultima 'MODELO: RESNET50')"; M="$(ultima 'MODELO: MOBILENET_V3_LARGE')"
            rn=-1; mn=-1
            [[ -n "$R" ]] && rn=$(numero_da "$R")
            [[ -n "$M" ]] && mn=$(numero_da "$M")
            if (( mn > rn )); then ROTULO="🟧 MobileNetV3-Large"; else ROTULO="🟥 ResNet50"; fi
            ;;
    esac
fi

echo "════════════════════════════════════════════════════"
echo " STATUS DA VALIDAÇÃO CRUZADA — $(date +'%H:%M:%S')"
echo "════════════════════════════════════════════════════"
echo "📍 Etapa:  $ROTULO"

# ---------------- 2. Fold atual ----------------
FOLD_LINHA="$(ultima 'FOLD [0-9]+/[0-9]+')"
[[ -n "$FOLD_LINHA" ]] && echo "📂 Fold:   $(texto_de "$FOLD_LINHA")"

# ---------------- 3. Época + métricas, conforme a etapa ----------------
case "$ETAPA_ATUAL" in
    longformer)
        echo "🔁 Época:  $(texto_de "$ATIV_LONGFORMER")"
        ;;
    resnet_familia)
        VAL="$(ultima '\[Val\] Loss: [0-9.]+ \| Acc: [0-9.]+% \| F1-Macro: [0-9.]+ \| Recall C1: [0-9.]+')"
        echo "🔁 $(texto_de "$ATIV_RESNET")"
        [[ -n "$VAL" ]] && echo "   $(texto_de "$VAL")"
        ;;
    yolo)
        echo "🔁 Época:  $(awk '{print $1}' <<< "$(texto_de "$ATIV_YOLO")")"
        ;;
    qwen)
        echo "🔁 Progresso: $(texto_de "$ATIV_QWEN")"
        ;;
esac

# ---------------- 4. Folds concluídos por modelo (só a varredura mais recente) ----------------
echo "────────────────────────────────────────────────────"
echo "Folds concluídos (varredura mais recente):"
for par in "YOLO:finetunings/YOLO/runs/yolo26x-cls" \
           "LongFormer:finetunings/LongFormer/runs/longformer-base" \
           "ResNet50:finetunings/ResNet/runs/resnet50" \
           "MobileNet:finetunings/ResNet/runs/mobilenet_v3_large"; do
    nome="${par%%:*}"; pasta="$RAIZ/${par#*:}"
    varredura=$(ls -dt "$pasta"/runs_*folds 2>/dev/null | head -1)
    if [[ -n "$varredura" ]]; then
        n=$(find "$varredura" -maxdepth 1 -name "run_*" -exec test -e "{}/test_metrics.json" \; -print 2>/dev/null | wc -l)
        avisos=""
        # A MobileNet teve um bug de lr (5e-4 herdado do ResNet50, corrigido para
        # 3e-4) — sinaliza se a varredura mais recente ainda é a versão errada.
        if [[ "$nome" == "MobileNet" ]]; then
            algum_hp=$(find "$varredura" -maxdepth 1 -name "run_*" -print -quit)
            if [[ -n "$algum_hp" && -f "$algum_hp/train_hyperparameters.json" ]]; then
                lr=$(grep -oE '"lr": [0-9.e-]+' "$algum_hp/train_hyperparameters.json" | head -1)
                [[ "$lr" == *"0.0005"* || "$lr" == *"5e-04"* ]] && avisos="  ⚠️ lr=5e-4 (errado — será substituída)"
            fi
        fi
        printf "  %-12s %s/10  (%s)%s\n" "$nome" "$n" "$(basename "$varredura")" "$avisos"
    else
        printf "  %-12s ainda não iniciado\n" "$nome"
    fi
done
echo "════════════════════════════════════════════════════"
