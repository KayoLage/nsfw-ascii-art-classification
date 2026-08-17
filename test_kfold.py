# test_kfold.py
#
# Análise estatística dos resultados da validação cruzada K-Fold (SIBGRAPI 2026).
#
# Lê os arquivos reports/test_metrics_<modelo>_cv.json — produzidos por
# finetunings/*/main.py via utils.aggregate_cv_metrics() — e responde a duas
# perguntas que a média ± desvio padrão sozinha não responde:
#
#   1. Qual a incerteza real de cada métrica?  -> desvio padrão amostral (ddof=1),
#      erro padrão e intervalo de confiança de 95% via distribuição t de Student.
#   2. A diferença entre dois modelos é significativa ou é ruído dos folds?
#      -> testes pareados fold a fold (cada modelo viu exatamente o mesmo
#      particionamento, então o pareamento é legítimo e muito mais sensível
#      que um teste independente).
#
# TESTES APLICADOS EM CADA PAR DE MODELOS
# ---------------------------------------
# * t-test pareado (scipy.stats.ttest_rel): o teste clássico. Reportado por ser
#   o que se espera ver num artigo, MAS ele assume observações independentes —
#   o que é FALSO em k-fold, pois os conjuntos de treino dos folds se sobrepõem
#   fortemente (~89% em comum com k=10). Isso subestima a variância e infla a
#   taxa de falsos positivos. Use-o como referência, não como veredito.
#
# * t-test corrigido de Nadeau & Bengio (2003) — "corrected resampled t-test":
#   corrige exatamente esse problema inflando a variância pelo fator
#   (1/k + n_test/n_train). É o teste recomendado na literatura para comparar
#   modelos sob validação cruzada, e é o veredito que este script destaca.
#
# * Wilcoxon signed-rank: alternativa não paramétrica, sem suposição de
#   normalidade das diferenças. Serve de checagem de robustez quando o
#   Shapiro-Wilk (também reportado) rejeita a normalidade.
#
# Como são feitas várias comparações par a par, os p-valores recebem correção
# de Holm-Bonferroni para controlar o erro familiar (FWER).
#
# USO
# ---
#   python3 test_kfold.py                          # métrica padrão: f1_macro
#   python3 test_kfold.py --metric accuracy
#   python3 test_kfold.py --all-metrics            # tabela descritiva de todas
#   python3 test_kfold.py --latex                  # imprime tabela pronta p/ o artigo

import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np
from scipy import stats

# Métricas conhecidas do schema test_metrics.json (espelha utils.CV_METRIC_KEYS)
METRIC_KEYS = [
    "f1_macro", "accuracy",
    "f1_class_0", "f1_class_1",
    "precision_class_0", "precision_class_1",
    "recall_class_0", "recall_class_1",
    "roc_auc",
]

# Rótulos legíveis para as tabelas do artigo (0 = SFW, 1 = NSFW)
METRIC_LABELS = {
    "f1_macro": "F1-Macro",
    "accuracy": "Accuracy",
    "f1_class_0": "F1 (SFW)",
    "f1_class_1": "F1 (NSFW)",
    "precision_class_0": "Precision (SFW)",
    "precision_class_1": "Precision (NSFW)",
    "recall_class_0": "Recall (SFW)",
    "recall_class_1": "Recall (NSFW)",
    "roc_auc": "ROC-AUC",
}

REPORTS_DIR_PADRAO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
FINETUNINGS_DIR_PADRAO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "finetunings")


# ==============================================================================
# 1. CARGA DOS RESULTADOS POR FOLD
# ==============================================================================
def carregar_resultados_cv(reports_dir):
    """
    Varre reports/test_metrics_*_cv.json e devolve {nome_modelo: {fold: {métrica: valor}}}.

    O índice do fold vem do campo "fold" gravado por cada main.py. Ele é essencial:
    sem ele, um fold que falhou em um modelo mas não em outro desalinharia o
    pareamento e compararia silenciosamente folds diferentes entre si.
    """
    padrao = os.path.join(reports_dir, "test_metrics_*_cv.json")
    arquivos = sorted(glob.glob(padrao))

    if not arquivos:
        sys.exit(
            f"❌ Nenhum arquivo '{padrao}' encontrado.\n"
            f"   Rode ./run_cv_pipeline.sh (ou os finetunings/*/main.py) antes desta análise."
        )

    resultados = {}
    grupos = {}
    arquiteturas = {}
    for caminho in arquivos:
        nome = os.path.basename(caminho)[len("test_metrics_"):-len("_cv.json")]

        with open(caminho, "r", encoding="utf-8") as f:
            dados = json.load(f)

        folds = dados.get("folds", [])
        if not folds:
            print(f"⚠️  '{nome}': arquivo sem a lista 'folds'. Ignorando.")
            continue

        por_fold = {}
        for posicao, m in enumerate(folds):
            # Resultados gerados antes da inclusão do campo "fold" caem no índice posicional
            idx = m.get("fold", posicao)
            por_fold[idx] = m

        resultados[nome] = por_fold
        if dados.get("run_group_dir"):
            grupos[nome] = dados["run_group_dir"]

        arqs = {m.get("model_architecture") for m in folds if m.get("model_architecture")}
        if len(arqs) == 1:
            arquiteturas.setdefault(arqs.pop(), []).append(nome)

        print(f"📥 {nome}: {len(por_fold)} folds carregados de {os.path.basename(caminho)}")

    # Dois arquivos _cv.json apontando para a MESMA arquitetura significam que o
    # modelo entraria duas vezes na análise — inclusive comparado consigo mesmo.
    # Acontece se o nome gravado por main.py divergir do usado por --from-runs.
    for arq, nomes in arquiteturas.items():
        if len(nomes) > 1:
            print(f"\n⚠️  '{arq}' aparece em {len(nomes)} arquivos _cv.json: {', '.join(nomes)}")
            print("   O mesmo modelo entraria duplicado na análise. Mantendo apenas "
                  f"'{nomes[0]}' — apague os demais de reports/ para silenciar este aviso.")
            for extra in nomes[1:]:
                resultados.pop(extra, None)
                grupos.pop(extra, None)

    return resultados, grupos


def _fold_da_run(run_dir):
    """
    Descobre o índice do fold de uma run. A fonte autoritativa é o campo "fold"
    gravado em train_hyperparameters.json; o sufixo "_fold{k}" do nome da pasta
    serve de plano B para runs antigas.
    """
    hp = os.path.join(run_dir, "train_hyperparameters.json")
    if os.path.exists(hp):
        try:
            with open(hp, "r", encoding="utf-8") as f:
                fold = json.load(f).get("fold")
            if fold is not None:
                return int(fold)
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    base = os.path.basename(run_dir.rstrip("/"))
    if "_fold" in base:
        sufixo = base.rsplit("_fold", 1)[1]
        if sufixo.isdigit():
            return int(sufixo)
    return None


def _modelo_da_run(run_dir, metricas):
    """
    Nome do modelo: preferimos o campo model_architecture do próprio
    test_metrics.json; senão, a pasta entre runs/ e a run (ResNet grava
    runs/<arquitetura>/run_...); senão, o nome do subpacote (LongFormer, YOLO).
    """
    if metricas.get("model_architecture"):
        return str(metricas["model_architecture"])

    partes = os.path.abspath(run_dir).split(os.sep)
    if "runs" in partes:
        i = partes.index("runs")
        if i + 2 < len(partes):      # runs/<arquitetura>/run_.../
            return partes[i + 1]
        if i > 0:                    # <subpacote>/runs/run_.../
            return partes[i - 1]
    return "desconhecido"


def _pasta_da_varredura(run_dirs):
    """
    Pasta que agrupa os folds de uma varredura: o diretório pai comum das runs.
    No layout novo isso é runs/<modelo>/runs_<timestamp>_<k>folds/; no layout
    antigo (runs soltas) cai no diretório do modelo, que ainda é um lugar válido
    para depositar o relatório.
    """
    pais = {os.path.dirname(os.path.abspath(d)) for d in run_dirs}
    if len(pais) == 1:
        return pais.pop()
    return os.path.commonpath([os.path.abspath(d) for d in run_dirs])


def reconstruir_cv_a_partir_das_runs(raiz, reports_dir):
    """
    Reconstrói os reports/test_metrics_<modelo>_cv.json varrendo recursivamente
    todos os test_metrics.json abaixo de `raiz`.

    Serve para dois casos:
      * a validação cruzada rodou mas o pipeline foi interrompido antes da
        agregação final (que só acontece ao fim do laço de folds em main.py) —
        os resultados por fold já estão em disco e não precisam ser retreinados;
      * analisar uma varredura específica, apontando `raiz` direto para
        runs/<modelo>/runs_<timestamp>_<k>folds/.

    Runs sem índice de fold (split único) são ignoradas.
    """
    padrao = os.path.join(raiz, "**", "test_metrics.json")
    arquivos = glob.glob(padrao, recursive=True)

    if not arquivos:
        sys.exit(f"❌ Nenhum test_metrics.json encontrado abaixo de {raiz}.")

    # (modelo, fold) -> (mtime, caminho, métricas). Em caso de repetição do mesmo
    # fold (retomada de execução, tentativa abortada), vence a run mais recente.
    melhores = {}
    descartadas = []

    for caminho in arquivos:
        run_dir = os.path.dirname(caminho)
        fold = _fold_da_run(run_dir)
        if fold is None:
            continue  # run de split único, não faz parte da validação cruzada

        with open(caminho, "r", encoding="utf-8") as f:
            metricas = json.load(f)

        modelo = _modelo_da_run(run_dir, metricas)
        chave = (modelo, fold)
        mtime = os.path.getmtime(caminho)

        if chave in melhores:
            anterior = melhores[chave]
            perdedor = anterior if anterior[0] < mtime else (mtime, run_dir, metricas)
            descartadas.append((chave, perdedor[1]))
            if anterior[0] >= mtime:
                continue

        melhores[chave] = (mtime, run_dir, metricas)

    if descartadas:
        print(f"\n⚠️  {len(descartadas)} run(s) duplicada(s) do mesmo fold — mantida a mais recente:")
        for (modelo, fold), run_dir in descartadas:
            print(f"     descartada: {modelo} fold{fold} -> {os.path.basename(run_dir)}")

    # Agrupa por modelo e grava o _cv.json no mesmo schema de aggregate_cv_metrics()
    por_modelo = {}
    dirs_por_modelo = {}
    for (modelo, fold), (_, run_dir, metricas) in melhores.items():
        por_modelo.setdefault(modelo, []).append({**metricas, "fold": fold})
        dirs_por_modelo.setdefault(modelo, []).append(run_dir)

    os.makedirs(reports_dir, exist_ok=True)
    print()

    for modelo, folds in sorted(por_modelo.items()):
        folds.sort(key=lambda m: m["fold"])

        resumo = {
            "n_folds": len(folds),
            "run_group_dir": _pasta_da_varredura(dirs_por_modelo[modelo]),
            "folds": folds,
        }
        for key in METRIC_KEYS:
            valores = [m[key] for m in folds if m.get(key) is not None]
            if not valores:
                resumo[f"{key}_mean"] = None
                resumo[f"{key}_std"] = None
                continue
            arr = np.array(valores, dtype=np.float64)
            resumo[f"{key}_mean"] = float(arr.mean())
            resumo[f"{key}_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0

        destino = os.path.join(reports_dir, f"test_metrics_{modelo}_cv.json")
        with open(destino, "w", encoding="utf-8") as f:
            json.dump(resumo, f, indent=4, ensure_ascii=False)

        indices = [m["fold"] for m in folds]
        print(f"🔧 {modelo}: {len(folds)} folds {indices} -> {os.path.basename(destino)}")

    return por_modelo


def vetor_da_metrica(por_fold, metrica, folds_ordenados):
    """Extrai o vetor da métrica na ordem dos folds pedidos (NaN quando ausente)."""
    valores = []
    for k in folds_ordenados:
        v = por_fold.get(k, {}).get(metrica)
        valores.append(np.nan if v is None else float(v))
    return np.array(valores, dtype=np.float64)


# ==============================================================================
# 2. ESTATÍSTICA DESCRITIVA
# ==============================================================================
def estatisticas_descritivas(valores, confianca=0.95):
    """Média, desvio padrão amostral (ddof=1), erro padrão e IC de 95% via t de Student."""
    v = valores[~np.isnan(valores)]
    n = len(v)
    if n == 0:
        return None

    media = float(v.mean())
    desvio = float(v.std(ddof=1)) if n > 1 else 0.0
    erro_padrao = desvio / np.sqrt(n) if n > 1 else 0.0

    if n > 1:
        margem = stats.t.ppf((1 + confianca) / 2, df=n - 1) * erro_padrao
        ic = (media - margem, media + margem)
    else:
        ic = (media, media)

    return {
        "n_folds": n,
        "mean": media,
        "std": desvio,
        "sem": float(erro_padrao),
        "ci95_low": float(ic[0]),
        "ci95_high": float(ic[1]),
        "min": float(v.min()),
        "median": float(np.median(v)),
        "max": float(v.max()),
    }


# ==============================================================================
# 3. TESTES ESTATÍSTICOS PAREADOS
# ==============================================================================
def t_test_corrigido_nadeau_bengio(diferencas, rho):
    """
    t-test pareado com a correção de variância de Nadeau & Bengio (2003).

    Em k-fold, os conjuntos de treino dos folds se sobrepõem, logo as k medidas
    NÃO são independentes e o t-test comum subestima a variância. A correção
    multiplica a variância por (1/k + rho), onde rho = n_test/n_train.

        t = média(d) / sqrt( (1/k + rho) * var(d) ),   gl = k - 1
    """
    d = diferencas[~np.isnan(diferencas)]
    k = len(d)
    if k < 2:
        return None

    media = d.mean()
    variancia = d.var(ddof=1)

    if variancia == 0:
        # Diferença constante entre os modelos: p=0 se houver diferença, p=1 se idênticos
        return {"t": float("inf") if media != 0 else 0.0,
                "p_value": 0.0 if media != 0 else 1.0,
                "df": k - 1}

    denominador = np.sqrt((1.0 / k + rho) * variancia)
    t = media / denominador
    p = 2 * stats.t.sf(np.abs(t), df=k - 1)

    return {"t": float(t), "p_value": float(p), "df": k - 1}


def cohen_d_pareado(diferencas):
    """Tamanho de efeito para amostras pareadas: média(d) / desvio(d)."""
    d = diferencas[~np.isnan(diferencas)]
    if len(d) < 2:
        return None
    desvio = d.std(ddof=1)
    return float(d.mean() / desvio) if desvio > 0 else float("inf")


def interpretar_cohen_d(d):
    if d is None:
        return "n/a"
    a = abs(d)
    if a == float("inf"):
        return "perfeito"
    if a < 0.2:
        return "desprezível"
    if a < 0.5:
        return "pequeno"
    if a < 0.8:
        return "médio"
    return "grande"


def holm_bonferroni(p_values, alpha=0.05):
    """
    Correção de Holm-Bonferroni (step-down) para múltiplas comparações.
    Mais poderosa que Bonferroni simples e igualmente válida para o FWER.
    Devolve (p_ajustados, rejeitou_h0) na ordem original de entrada.
    """
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([]), np.array([], dtype=bool)

    ordem = np.argsort(p)
    p_ordenado = p[ordem]

    # Com os p ordenados de forma crescente, o p ajustado do i-ésimo (0-indexado) é
    # o máximo acumulado de (n - i) * p_i — o "step-down" que dá nome ao método —
    # e o resultado é truncado em 1.0 para continuar sendo um p-valor válido.
    ajustado = np.maximum.accumulate((n - np.arange(n)) * p_ordenado)
    ajustado = np.minimum(ajustado, 1.0)

    saida = np.empty(n, dtype=np.float64)
    saida[ordem] = ajustado
    return saida, saida < alpha


# ==============================================================================
# 3b. TESTES OMNIBUS (TODOS OS MODELOS DE UMA VEZ)
# ==============================================================================
def _matriz_folds_por_modelo(resultados, metrica, folds_comuns):
    """
    Monta a matriz (folds x modelos) da métrica, mantendo só os folds em que
    TODOS os modelos têm valor. Devolve (nomes_dos_modelos, matriz).
    """
    modelos = sorted(resultados.keys())
    colunas = [vetor_da_metrica(resultados[m], metrica, folds_comuns) for m in modelos]
    X = np.column_stack(colunas)
    completos = ~np.isnan(X).any(axis=1)
    return modelos, X[completos]


def teste_omnibus(resultados, metrica, folds_comuns):
    """
    Testa a hipótese global "todos os modelos têm o mesmo desempenho" ANTES de
    olhar par a par — o protocolo padrão em comparação de classificadores
    (Demšar, 2006). Dois sabores, ambos tratando o fold como bloco pareado:

    * ANOVA de medidas repetidas (paramétrica): decompõe a variância em efeito
      de modelo, efeito de fold e resíduo. Como o efeito de fold sai da conta,
      ela é bem mais sensível que uma ANOVA comum — a dificuldade intrínseca de
      cada partição deixa de virar ruído.

    * Friedman (não paramétrica): usa só o ranking dos modelos dentro de cada
      fold, sem supor normalidade nem homocedasticidade.

    Só faz sentido com 3+ modelos: com 2, o próprio teste pareado já é o omnibus.
    """
    modelos, X = _matriz_folds_por_modelo(resultados, metrica, folds_comuns)
    k, m = X.shape

    if m < 3:
        return {"aplicavel": False,
                "motivo": "menos de 3 modelos — o teste pareado já responde à pergunta global",
                "n_modelos": m, "n_folds": k}
    if k < 3:
        return {"aplicavel": False, "motivo": "menos de 3 folds completos",
                "n_modelos": m, "n_folds": k}

    # ---- ANOVA de medidas repetidas (dois fatores sem repetição) ----
    media_geral = X.mean()
    media_por_modelo = X.mean(axis=0)
    media_por_fold = X.mean(axis=1)

    ss_modelo = k * np.sum((media_por_modelo - media_geral) ** 2)
    ss_fold = m * np.sum((media_por_fold - media_geral) ** 2)
    ss_total = np.sum((X - media_geral) ** 2)
    ss_erro = ss_total - ss_modelo - ss_fold

    gl_modelo = m - 1
    gl_erro = (m - 1) * (k - 1)

    # Casos degenerados antes da divisão: sem variação ENTRE modelos não há efeito
    # nenhum a detectar (F=0, p=1) — o que é diferente de resíduo nulo com modelos
    # separados, aí a separação é perfeita (F=inf, p=0).
    if np.isclose(ss_modelo, 0.0):
        f_stat, p_anova = 0.0, 1.0
    elif ss_erro <= 0 or gl_erro <= 0:
        f_stat, p_anova = float("inf"), 0.0
    else:
        f_stat = (ss_modelo / gl_modelo) / (ss_erro / gl_erro)
        p_anova = float(stats.f.sf(f_stat, gl_modelo, gl_erro))

    # ---- Friedman ----
    # Empate total em todos os folds deixa a estatística 0/0; nesse caso não há
    # evidência de diferença alguma, então o p correto é 1 e não NaN.
    with np.errstate(invalid="ignore", divide="ignore"):
        try:
            chi2, p_friedman = stats.friedmanchisquare(*[X[:, j] for j in range(m)])
            chi2, p_friedman = float(chi2), float(p_friedman)
        except ValueError:
            chi2, p_friedman = float("nan"), float("nan")
    if np.isnan(p_friedman) and np.allclose(X.std(axis=1), 0):
        chi2, p_friedman = 0.0, 1.0

    # Ranking médio (1 = melhor dentro do fold), base do Friedman e do Nemenyi
    ranks = np.apply_along_axis(lambda linha: stats.rankdata(-linha), 1, X)
    rank_medio = ranks.mean(axis=0)

    return {
        "aplicavel": True,
        "n_modelos": m,
        "n_folds": k,
        "anova_medidas_repetidas": {"F": float(f_stat), "df_modelo": gl_modelo,
                                    "df_erro": gl_erro, "p_value": p_anova},
        "friedman": {"chi2": chi2, "df": m - 1, "p_value": p_friedman},
        "rank_medio": {mod: float(r) for mod, r in zip(modelos, rank_medio)},
    }


def nemenyi_posthoc(resultados, metrica, folds_comuns, alpha=0.05):
    """
    Post-hoc de Nemenyi: compara todos contra todos usando os ranks médios.
    Dois modelos diferem se |rank_i - rank_j| >= CD, com

        CD = q_alpha * sqrt( m(m+1) / (6k) )

    onde q_alpha vem da distribuição do studentized range dividida por sqrt(2).
    É o par natural do Friedman e já embute o ajuste de multiplicidade.
    """
    modelos, X = _matriz_folds_por_modelo(resultados, metrica, folds_comuns)
    k, m = X.shape
    if m < 3 or k < 2:
        return None

    ranks = np.apply_along_axis(lambda linha: stats.rankdata(-linha), 1, X)
    rank_medio = ranks.mean(axis=0)

    q_alpha = stats.studentized_range.ppf(1 - alpha, m, np.inf) / np.sqrt(2)
    cd = float(q_alpha * np.sqrt(m * (m + 1) / (6.0 * k)))

    pares = []
    for i, j in itertools.combinations(range(m), 2):
        diff = abs(rank_medio[i] - rank_medio[j])
        pares.append({
            "modelo_a": modelos[i], "modelo_b": modelos[j],
            "rank_a": float(rank_medio[i]), "rank_b": float(rank_medio[j]),
            "diferenca_de_rank": float(diff),
            "significativo": bool(diff >= cd),
        })

    return {"critical_difference": cd, "alpha": alpha, "n_modelos": m, "n_folds": k,
            "rank_medio": {mod: float(r) for mod, r in zip(modelos, rank_medio)},
            "pares": pares}


def imprimir_omnibus(omnibus, nemenyi, metrica):
    print(f"\n🌐 TESTE OMNIBUS (todos os modelos de uma vez) — {METRIC_LABELS.get(metrica, metrica)}")
    print("═" * 90)

    if not omnibus.get("aplicavel"):
        print(f"   Não aplicável: {omnibus['motivo']}.")
        print(f"   ({omnibus['n_modelos']} modelo(s), {omnibus['n_folds']} fold(s) completos)")
        print("═" * 90)
        return

    a = omnibus["anova_medidas_repetidas"]
    f = omnibus["friedman"]
    print(f"   H0: todos os {omnibus['n_modelos']} modelos têm o mesmo desempenho médio.")
    print(f"   ANOVA de medidas repetidas: F({a['df_modelo']},{a['df_erro']}) = {a['F']:.4f}, p = {a['p_value']:.4f}")
    print(f"   Friedman:                   chi2({f['df']}) = {f['chi2']:.4f}, p = {f['p_value']:.4f}")

    print("\n   Rank médio (1 = melhor):")
    for mod, r in sorted(omnibus["rank_medio"].items(), key=lambda x: x[1]):
        print(f"     {mod:<28}{r:.3f}")

    rejeitou = a["p_value"] < 0.05 or f["p_value"] < 0.05
    if rejeitou:
        print("\n   ✅ H0 rejeitada: existe diferença entre os modelos. Post-hoc abaixo localiza onde.")
    else:
        print("\n   — H0 não rejeitada: os modelos são estatisticamente indistinguíveis no conjunto.")
        print("     Interprete os pares abaixo com cautela: sem sinal global, achados isolados")
        print("     têm alta chance de ser ruído.")

    if nemenyi:
        print(f"\n   Post-hoc de Nemenyi (alpha={nemenyi['alpha']}): "
              f"Critical Difference = {nemenyi['critical_difference']:.4f}")
        for p in sorted(nemenyi["pares"], key=lambda x: -x["diferenca_de_rank"]):
            marca = "✅ difere" if p["significativo"] else "— n.s."
            print(f"     {p['modelo_a']:<24} vs {p['modelo_b']:<24} "
                  f"Δrank={p['diferenca_de_rank']:.3f}  {marca}")

    print("═" * 90)


def comparar_pares(resultados, metrica, folds_comuns, rho, alpha=0.05):
    """Roda todos os testes pareados para cada par de modelos na métrica escolhida."""
    modelos = sorted(resultados.keys())
    comparacoes = []

    for a, b in itertools.combinations(modelos, 2):
        va = vetor_da_metrica(resultados[a], metrica, folds_comuns)
        vb = vetor_da_metrica(resultados[b], metrica, folds_comuns)

        validos = ~(np.isnan(va) | np.isnan(vb))
        va, vb = va[validos], vb[validos]
        if len(va) < 2:
            continue

        d = va - vb

        # t-test pareado clássico (otimista sob k-fold, ver cabeçalho)
        t_stat, p_pareado = stats.ttest_rel(va, vb)

        # t-test corrigido de Nadeau & Bengio (o veredito recomendado)
        corrigido = t_test_corrigido_nadeau_bengio(d, rho)

        # Wilcoxon: exige ao menos uma diferença não nula
        if np.allclose(d, 0):
            p_wilcoxon = 1.0
        else:
            try:
                _, p_wilcoxon = stats.wilcoxon(va, vb)
            except ValueError:
                p_wilcoxon = float("nan")

        # Shapiro-Wilk nas diferenças: justifica (ou não) o uso do t-test
        p_shapiro = float(stats.shapiro(d).pvalue) if len(d) >= 3 else float("nan")

        comparacoes.append({
            "modelo_a": a,
            "modelo_b": b,
            "n_folds": int(len(va)),
            "media_a": float(va.mean()),
            "media_b": float(vb.mean()),
            "diferenca_media": float(d.mean()),
            "diferenca_std": float(d.std(ddof=1)),
            "t_pareado": float(t_stat),
            "p_pareado": float(p_pareado),
            "t_corrigido": corrigido["t"] if corrigido else None,
            "p_corrigido": corrigido["p_value"] if corrigido else None,
            "p_wilcoxon": float(p_wilcoxon),
            "p_shapiro_normalidade": p_shapiro,
            "cohen_d": cohen_d_pareado(d),
        })

    # Correção para múltiplas comparações sobre o teste que serve de veredito
    if comparacoes:
        p_corr = [c["p_corrigido"] if c["p_corrigido"] is not None else 1.0 for c in comparacoes]
        ajustados, rejeitou = holm_bonferroni(p_corr, alpha=alpha)
        for c, pa, rej in zip(comparacoes, ajustados, rejeitou):
            c["p_corrigido_holm"] = float(pa)
            c["significativo"] = bool(rej)

        p_par = [c["p_pareado"] for c in comparacoes]
        ajustados_par, _ = holm_bonferroni(p_par, alpha=alpha)
        for c, pa in zip(comparacoes, ajustados_par):
            c["p_pareado_holm"] = float(pa)

    return comparacoes


# ==============================================================================
# 4. RELATÓRIOS
# ==============================================================================
def imprimir_descritiva(resultados, metricas, folds_comuns):
    modelos = sorted(resultados.keys())

    for metrica in metricas:
        linhas = []
        for m in modelos:
            est = estatisticas_descritivas(vetor_da_metrica(resultados[m], metrica, folds_comuns))
            if est:
                linhas.append((m, est))

        if not linhas:
            continue

        print(f"\n📊 {METRIC_LABELS.get(metrica, metrica)}")
        print("─" * 100)
        print(f"{'Modelo':<24}{'n':>4}{'Média':>10}{'Desvio':>10}{'IC 95%':>22}{'Mín':>10}{'Mediana':>10}{'Máx':>10}")
        print("─" * 100)

        for m, e in sorted(linhas, key=lambda x: -x[1]["mean"]):
            ic = f"[{e['ci95_low']:.4f}, {e['ci95_high']:.4f}]"
            print(f"{m:<24}{e['n_folds']:>4}{e['mean']:>10.4f}{e['std']:>10.4f}{ic:>22}"
                  f"{e['min']:>10.4f}{e['median']:>10.4f}{e['max']:>10.4f}")
        print("─" * 100)


def imprimir_comparacoes(comparacoes, metrica, alpha, rho, k):
    if not comparacoes:
        print("\n⚠️  Menos de dois modelos com folds em comum — sem comparações pareadas.")
        return

    print(f"\n🔬 TESTES PAREADOS — {METRIC_LABELS.get(metrica, metrica)}")
    print(f"   Correção de Nadeau & Bengio: rho = n_test/n_train = {rho:.4f} | fator de variância = (1/{k} + {rho:.4f}) = {1/k + rho:.4f}")
    print(f"   Ajuste de múltiplas comparações: Holm-Bonferroni (alpha = {alpha})")
    print("═" * 118)
    print(f"{'Comparação':<40}{'Δ média':>10}{'Cohen d':>10}{'p pareado':>12}{'p corrigido':>13}{'p Holm':>10}{'Wilcoxon':>10}{'Veredito':>12}")
    print("═" * 118)

    for c in sorted(comparacoes, key=lambda x: x["p_corrigido_holm"]):
        par = f"{c['modelo_a']} vs {c['modelo_b']}"
        efeito = f"{c['cohen_d']:.2f}" if c["cohen_d"] is not None else "n/a"
        veredito = "✅ signif." if c["significativo"] else "— n.s."
        print(f"{par:<40}{c['diferenca_media']:>+10.4f}{efeito:>10}"
              f"{c['p_pareado']:>12.4f}{c['p_corrigido']:>13.4f}"
              f"{c['p_corrigido_holm']:>10.4f}{c['p_wilcoxon']:>10.4f}{veredito:>12}")
    print("═" * 118)

    print("\n📌 Leitura:")
    print("   Δ média > 0 significa que o primeiro modelo do par teve desempenho superior.")
    print("   'p corrigido' (Nadeau & Bengio) é o veredito recomendado; 'p pareado' é o t-test")
    print("   clássico, otimista porque ignora a sobreposição dos treinos entre folds.")

    nao_normais = [c for c in comparacoes
                   if not np.isnan(c["p_shapiro_normalidade"]) and c["p_shapiro_normalidade"] < 0.05]
    if nao_normais:
        print(f"\n⚠️  Shapiro-Wilk rejeitou normalidade das diferenças em {len(nao_normais)} par(es):")
        for c in nao_normais:
            print(f"     {c['modelo_a']} vs {c['modelo_b']} (p={c['p_shapiro_normalidade']:.4f}) "
                  f"→ prefira o Wilcoxon (p={c['p_wilcoxon']:.4f}) nesse par.")
    else:
        print("\n✅ Shapiro-Wilk não rejeitou a normalidade das diferenças em nenhum par (t-test aplicável).")


def imprimir_latex(resultados, metricas, folds_comuns):
    modelos = sorted(resultados.keys())

    print("\n" + "=" * 70)
    print("TABELA LATEX (média ± desvio padrão sobre os folds)")
    print("=" * 70)
    print("\\begin{table}[t]")
    print("\\centering")
    print(f"\\caption{{Resultados da validação cruzada estratificada de {len(folds_comuns)} folds (média $\\pm$ desvio padrão).}}")
    print("\\label{tab:cv-results}")
    print("\\begin{tabular}{l" + "c" * len(metricas) + "}")
    print("\\toprule")
    print("Modelo & " + " & ".join(METRIC_LABELS.get(m, m) for m in metricas) + " \\\\")
    print("\\midrule")

    for m in modelos:
        celulas = []
        for metrica in metricas:
            e = estatisticas_descritivas(vetor_da_metrica(resultados[m], metrica, folds_comuns))
            celulas.append(f"${e['mean']:.3f} \\pm {e['std']:.3f}$" if e else "--")
        nome_latex = m.replace("_", r"\_")
        print(nome_latex + " & " + " & ".join(celulas) + r" \\")

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


# ==============================================================================
# 5. ENTRYPOINT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Estatística descritiva e testes de significância sobre os resultados do K-Fold.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--reports-dir", default=REPORTS_DIR_PADRAO,
                        help="Pasta com os test_metrics_*_cv.json (padrão: reports/).")
    parser.add_argument("--metric", default="f1_macro", choices=METRIC_KEYS,
                        help="Métrica usada nos testes pareados (padrão: f1_macro).")
    parser.add_argument("--all-metrics", action="store_true",
                        help="Mostra a tabela descritiva de todas as métricas disponíveis.")
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="Nível de significância (padrão: 0.05).")
    parser.add_argument("--rho", type=float, default=None,
                        help="Razão n_test/n_train da correção de Nadeau & Bengio "
                             "(padrão: 1/(k-1), o valor canônico para k-fold).")
    parser.add_argument("--latex", action="store_true",
                        help="Também imprime a tabela em LaTeX pronta para o artigo.")
    parser.add_argument("--out", default=None,
                        help="Salva o relatório completo em JSON neste caminho "
                             "(padrão: reports/kfold_statistical_analysis.json).")
    parser.add_argument("--from-runs", nargs="?", const=FINETUNINGS_DIR_PADRAO, default=None,
                        metavar="DIR",
                        help="Reconstrói os reports/test_metrics_*_cv.json varrendo os "
                             "test_metrics.json de cada run. Sem argumento varre finetunings/ "
                             "inteiro; com um DIR, varre só aquela pasta (ex.: uma varredura "
                             "runs/<modelo>/runs_<timestamp>_<k>folds/).")
    parser.add_argument("--sem-copia-nas-runs", action="store_true",
                        help="Não deposita a cópia do relatório dentro da pasta de cada "
                             "varredura; grava apenas em reports/.")
    parser.add_argument("--pairwise-models", nargs="+", default=None, metavar="MODELO",
                        help="Restringe o omnibus e os testes pareados a estes modelos. "
                             "A tabela descritiva (média ± desvio, IC 95%%) continua "
                             "cobrindo TODOS. Use para deixar baselines (ex.: zero-shot) "
                             "fora das comparações e não desperdiçar poder estatístico "
                             "com a correção de múltiplas comparações.")
    args = parser.parse_args()

    print("=" * 70)
    print("📈 ANÁLISE ESTATÍSTICA DA VALIDAÇÃO CRUZADA K-FOLD")
    print("=" * 70)

    if args.from_runs:
        print(f"\n🔎 Reconstruindo agregados de CV varrendo: {args.from_runs}")
        reconstruir_cv_a_partir_das_runs(args.from_runs, args.reports_dir)
        print()

    resultados, grupos = carregar_resultados_cv(args.reports_dir)
    if not resultados:
        sys.exit("❌ Nenhum resultado válido carregado.")

    pastas_das_varreduras = set(grupos.values())

    # Só folds presentes em TODOS os modelos entram nos testes pareados —
    # comparar modelos sobre folds distintos invalidaria o pareamento.
    conjuntos = [set(v.keys()) for v in resultados.values()]
    folds_comuns = sorted(set.intersection(*conjuntos))
    todos = sorted(set.union(*conjuntos))

    if len(folds_comuns) < len(todos):
        faltando = sorted(set(todos) - set(folds_comuns))
        print(f"\n⚠️  Folds ausentes em pelo menos um modelo: {faltando}")
        print(f"   Os testes pareados usarão apenas os {len(folds_comuns)} folds comuns a todos.")

    if not folds_comuns:
        sys.exit("❌ Nenhum fold em comum entre os modelos — pareamento impossível.")

    k = len(folds_comuns)
    rho = args.rho if args.rho is not None else 1.0 / (k - 1) if k > 1 else 0.0

    print(f"\n🧩 Modelos: {len(resultados)} | Folds comuns: {k} {folds_comuns}")

    metricas = METRIC_KEYS if args.all_metrics else [args.metric, "accuracy"]
    # Mantém a ordem e remove duplicatas, descartando métricas sem nenhum dado
    vistas, metricas_finais = set(), []
    for m in metricas:
        if m in vistas:
            continue
        vistas.add(m)
        if any(not np.all(np.isnan(vetor_da_metrica(r, m, folds_comuns))) for r in resultados.values()):
            metricas_finais.append(m)

    imprimir_descritiva(resultados, metricas_finais, folds_comuns)

    # A descritiva cobre todos os modelos; os testes de significância podem ser
    # restritos a um subconjunto (ex.: só os treinados, deixando baselines
    # zero-shot de fora — ver --pairwise-models).
    if args.pairwise_models:
        desconhecidos = [m for m in args.pairwise_models if m not in resultados]
        if desconhecidos:
            sys.exit(f"❌ Modelo(s) não encontrado(s) em {args.reports_dir}: {', '.join(desconhecidos)}\n"
                     f"   Disponíveis: {', '.join(sorted(resultados))}")
        resultados_testes = {m: resultados[m] for m in args.pairwise_models}
        fora = sorted(set(resultados) - set(args.pairwise_models))
        print(f"\n🎯 Testes de significância restritos a {len(resultados_testes)} modelo(s): "
              f"{', '.join(sorted(resultados_testes))}")
        if fora:
            print(f"   Fora das comparações (mas presentes na tabela descritiva): {', '.join(fora)}")
    else:
        resultados_testes = resultados

    # Protocolo: primeiro a pergunta global (algum modelo difere?), depois os pares.
    omnibus = teste_omnibus(resultados_testes, args.metric, folds_comuns)
    nemenyi = nemenyi_posthoc(resultados_testes, args.metric, folds_comuns, alpha=args.alpha)
    imprimir_omnibus(omnibus, nemenyi, args.metric)

    comparacoes = comparar_pares(resultados_testes, args.metric, folds_comuns, rho, alpha=args.alpha)
    imprimir_comparacoes(comparacoes, args.metric, args.alpha, rho, k)

    if args.latex:
        imprimir_latex(resultados, metricas_finais, folds_comuns)

    # ---------------- Relatório em JSON ----------------
    relatorio = {
        "metrica_dos_testes": args.metric,
        "alpha": args.alpha,
        "n_folds_comuns": k,
        "folds_comuns": folds_comuns,
        "rho_nadeau_bengio": rho,
        "modelos_nos_testes": sorted(resultados_testes),
        "modelos_apenas_descritiva": sorted(set(resultados) - set(resultados_testes)),
        "run_group_dir_por_modelo": grupos,
        "descritiva": {
            m: {
                metrica: estatisticas_descritivas(vetor_da_metrica(resultados[m], metrica, folds_comuns))
                for metrica in metricas_finais
            }
            for m in sorted(resultados)
        },
        "omnibus": omnibus,
        "nemenyi_posthoc": nemenyi,
        "comparacoes_pareadas": comparacoes,
    }

    destino = args.out or os.path.join(args.reports_dir, "kfold_statistical_analysis.json")
    os.makedirs(os.path.dirname(os.path.abspath(destino)), exist_ok=True)
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(relatorio, f, indent=4, ensure_ascii=False)

    print(f"\n💾 Relatório completo salvo em: {destino}")

    # Além do reports/ central, deposita uma cópia dentro da pasta de cada
    # varredura analisada (runs/<modelo>/runs_<timestamp>_<k>folds/), para que o
    # grupo de runs fique autocontido: pesos, métricas por fold e a estatística
    # agregada no mesmo lugar.
    if not args.sem_copia_nas_runs:
        for pasta in sorted(pastas_das_varreduras):
            if not os.path.isdir(pasta):
                continue
            copia = os.path.join(pasta, "kfold_statistical_analysis.json")
            if os.path.abspath(copia) == os.path.abspath(destino):
                continue
            with open(copia, "w", encoding="utf-8") as f:
                json.dump(relatorio, f, indent=4, ensure_ascii=False)
            print(f"   └── cópia na varredura: {os.path.relpath(copia)}")


if __name__ == "__main__":
    main()
