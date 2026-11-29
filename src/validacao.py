"""Fase 4.4 (reduzida para o prazo) — validacao humana do classificador, com ate 3 anotadores.

    python src/validacao.py amostrar   -> data/results/anotacao/*.xlsx (uma planilha por anotador) + gabarito.csv
    python src/validacao.py refazer    -> regrava as planilhas no layout atual, sem perder o que ja foi marcado
    python src/validacao.py avaliar    -> concordancia entre anotadores + desempenho do modelo

Layout: 4 colunas coloridas, uma por resposta; o anotador marca um X em uma delas (sem digitar rotulo).

Amostra: 700 manchetes (PETR4 170, ITUB4 90, VALE3 90, BTC 210, ETH 140), estratificadas pela classe prevista
para nao vir quase tudo neutro. Nao depende da classificacao completa: sorteia candidatos direto do GKG
e classifica so eles (mesmo modelo, mesma resposta).
- ORDEM POR PREFIXO: qualquer trecho inicial e amostra balanceada — o anotador pode parar onde o prazo mandar.
- anotador principal: as 700 (meta minima 400); anotadores 2 e 3: as 150 primeiras (meta minima 100),
  cada um em ordem propria, tambem por prefixo.
- a planilha NAO mostra a previsao do modelo (o anotador ancoraria nela).
Rotulos: pos, neg, neu, na ("na" = nao e sobre o ativo; sai das metricas, e a taxa de "na" e reportada como
PRECISAO DA SELECAO de documentos — Santos et al. 2023 descartaram ~50% assim).
Gabarito: maioria entre os anotadores na sobreposicao (empate -> principal); fora dela, o principal.
Concordancia: kappa de Cohen par a par e alfa de Krippendorff (nominal, N anotadores), como em Santos et al.
"""
import itertools
import sys
from collections import Counter

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix

from config import RAW_DIR, RESULTS_DIR, SEED, TODOS_ATIVOS

DIR = RESULTS_DIR / "anotacao"
# 700 = ~290 validas por idioma (margem de +-5 p.p. na acuracia) + ~15% de "na". Meta minima: 400 (plano do TCC1).
COTAS = {"PETR4": 170, "ITUB4": 90, "VALE3": 90, "BTC": 210, "ETH": 140}
N_SOBREPOSICAO = 150  # anotadores 2 e 3
N_MIN_PRINCIPAL, N_MIN_OUTROS = 400, 100  # metas minimas = o que o plano do TCC1 prometeu


def ordem_por_prefixo(df, seed):
    """Ordena de modo que QUALQUER prefixo seja amostra balanceada por ativo e classe prevista:
    cada item recebe a posicao relativa (0..1) que ocupa, ao acaso, dentro do proprio estrato."""
    rng = np.random.default_rng(seed)
    chave = pd.Series(0.0, index=df.index)
    for _, g in df.groupby(["ativo", "modelo"]):
        chave[g.index] = (rng.permutation(len(g)) + rng.random(len(g))) / len(g)
    return df.loc[chave.sort_values().index]
ANOTADORES = ["anotador_1_principal", "anotador_2", "anotador_3"]
ROTULOS = ["pos", "neg", "neu", "na"]
MAPA = {"p_pos": "pos", "p_neg": "neg", "p_neu": "neu"}
# uma coluna por resposta: (cabecalho, cor do cabecalho, cor das celulas)
COLUNAS = {"pos": ("POSITIVA\nboa para quem\ntem o ativo", "63BE7B", "E2F2E6"),
           "neg": ("NEGATIVA\nruim para quem\ntem o ativo", "F8696B", "FCE4E4"),
           "neu": ("NEUTRA\ninformativa,\nsem lado claro", "9DC3E6", "E6EFF8"),
           "na": ("NÃO É SOBRE\nO ATIVO\n(assunto é outro)", "FFC000", "FFF2CC")}


INSTRUCOES = """COMO ANOTAR (leia antes de começar — leva 3 minutos)

Faça NA ORDEM das linhas, de cima para baixo. Pode parar e continuar depois quando quiser: cada linha
feita já conta, e a ordem foi montada para que qualquer trecho inicial seja uma amostra equilibrada.
META: __META__

Para cada manchete, marque um X em UMA das 4 colunas coloridas:
  POSITIVA (verde)               = a manchete é BOA para quem tem o ativo (a ação da empresa, ou a criptomoeda)
  NEGATIVA (vermelho)            = a manchete é RUIM para quem tem o ativo
  NEUTRA (azul)                  = informativa, sem lado claro
  NÃO É SOBRE O ATIVO (amarelo)  = a empresa só aparece de passagem, ou o assunto é outro
A coluna "conferência" avisa se a linha ficou com mais de um X.

Ponto de vista: imagine que você tem o ativo da coluna "ativo" (PETR4 = Petrobras, ITUB4 = Itaú,
VALE3 = Vale, BTC = Bitcoin, ETH = Ethereum). Lendo SÓ a manchete, ela sugere algo bom, ruim ou nada?

Regras:
1. Julgue só pela manchete. Não pesquise a notícia.
2. Lado bom e lado ruim na mesma manchete: escolha o que predomina. Se ficar equilibrado: neu.
3. Previsão também conta: "Bitcoin pode chegar a US$ 100 mil" = pos; "analistas temem queda" = neg.
4. Pergunta ou análise sem direção ("Bitcoin price analysis", "o que esperar da Petrobras") = NEUTRA.
5. Se a empresa não é o assunto da manchete, marque NÃO É SOBRE O ATIVO, mesmo que ela seja citada.
6. Não existe resposta certa. Use seu julgamento e seja consistente do começo ao fim.
7. Não converse com os outros anotadores sobre as respostas até todos terminarem.
8. Dúvida? Escolha a melhor opção e, se quiser, escreva na coluna "observacao".

Exemplos:
  PETR4  "Petrobras tem lucro recorde no trimestre"                         -> POSITIVA
  PETR4  "Petrobras é multada em R$ 1 bilhão pelo Ibama"                    -> NEGATIVA
  PETR4  "Petrobras divulga calendário de resultados de 2025"               -> NEUTRA
  PETR4  "'Ficha limpa é uma grande lei', afirma leitor"                    -> NÃO É SOBRE O ATIVO
  ITUB4  "Itaú anuncia dividendos extraordinários"                          -> POSITIVA
  ITUB4  "MPT abre inquérito sobre financeira de Magalu e Itaú"             -> NEGATIVA
  BTC    "Bitcoin crashes 20% as exchange collapses"                        -> NEGATIVA
  BTC    "Bitcoin rallies to new all-time high"                             -> POSITIVA
  BTC    "Bitcoin price today: BTC trades at $96,000"                       -> NEUTRA
  ETH    "BlackRock buys $276 million worth of Ethereum"                    -> POSITIVA
"""


def planilha(df, caminho, meta, ja_marcado=None):
    """df: id, ativo, title. ja_marcado: Series id -> rotulo, para regravar sem perder o que foi feito."""
    ja_marcado = {} if ja_marcado is None else ja_marcado
    wb = Workbook()
    ins = wb.active
    ins.title = "instrucoes"
    for linha in INSTRUCOES.replace("__META__", meta).splitlines():
        ins.append([linha])
    ins.column_dimensions["A"].width = 110
    ins["A1"].font = Font(bold=True)
    ws = wb.create_sheet("anotacao")
    wb.active = 1
    ws.append(["id", "ativo", "manchete", *(c[0] for c in COLUNAS.values()), "conferência", "observacao"])
    for r in df.itertuples():
        marca = ja_marcado.get(r.id)
        ws.append([r.id, r.ativo, r.title, *("X" if marca == k else None for k in COLUNAS), None, None])
    n = len(df) + 1
    for i in range(2, n + 1):
        ws[f"H{i}"] = f'=IF(COUNTA(D{i}:G{i})>1,"ERRO: só 1 X",IF(COUNTA(D{i}:G{i})=1,"ok",""))'
    for col, (_, forte, clara) in zip("DEFG", COLUNAS.values()):
        ws[f"{col}1"].fill = PatternFill("solid", fgColor=forte)
        for (c,) in ws.iter_rows(min_row=2, max_row=n, min_col=ord(col) - 64, max_col=ord(col) - 64):
            c.fill = PatternFill("solid", fgColor=clara)
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.font = Font(bold=True, size=12)
    # linha com mais de um X fica vermelha inteira
    ws.conditional_formatting.add(f"A2:I{n}", FormulaRule(formula=[f"COUNTA($D2:$G2)>1"],
                                                          fill=PatternFill("solid", fgColor="FF9999")))
    for col, larg in zip("ABCDEFGHI", (6, 8, 80, 14, 14, 14, 14, 13, 30)):
        ws.column_dimensions[col].width = larg
    ws.row_dimensions[1].height = 48
    for c in ws[1]:
        c.font = Font(bold=True)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for (c,) in ws.iter_rows(min_row=2, max_row=n, min_col=3, max_col=3):
        c.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "D2"
    wb.save(caminho)


def ler_rotulos(arq):
    """Series id -> rotulo, so das linhas marcadas. Le o layout de X e o antigo (coluna "rotulo").
    Linha com mais de um X e erro: para com a lista das linhas a corrigir."""
    x = pd.read_excel(arq, sheet_name="anotacao")
    if "rotulo" in x:
        return x.dropna(subset=["rotulo"]).set_index("id")["rotulo"].astype(str).str.strip().str.lower()
    marcas = x[[c[0] for c in COLUNAS.values()]].notna()
    marcas.columns = list(COLUNAS)
    duplas = x.loc[marcas.sum(axis=1) > 1, "id"].tolist()
    assert not duplas, f"{arq.name}: mais de um X nas linhas de id {duplas}"
    feitas = marcas.any(axis=1)
    return pd.Series(marcas[feitas].idxmax(axis=1).values, index=x.loc[feitas, "id"].values, name="rotulo")


def refazer():
    for k, nome in enumerate(ANOTADORES):
        arq = DIR / f"{nome}.xlsx"
        x = pd.read_excel(arq, sheet_name="anotacao").rename(columns={"manchete": "title"})
        feito = ler_rotulos(arq)
        meta = (f"no mínimo as {N_MIN_PRINCIPAL} primeiras; as {len(x)} se der (~30 s por manchete)" if k == 0 else
                f"no mínimo as {N_MIN_OUTROS} primeiras; as {len(x)} se der (~30 s por manchete)")
        planilha(x, arq, meta, feito.to_dict())
        assert ler_rotulos(arq).to_dict() == feito.to_dict(), f"{nome}: marcacoes mudaram ao regravar"
        print(f"{nome}: {len(x)} manchetes, {len(feito)} ja marcadas preservadas")


def amostrar():
    from sentimento import classificar, modelo_de  # importa o FinBERT so aqui
    rng = np.random.default_rng(SEED)
    partes = []
    for ativo, cota in COTAS.items():
        d = pd.read_parquet(RAW_DIR / f"gkg_{ativo}.parquet", columns=["title", "url", "em_titulo"])
        d = d.dropna(subset=["title"]).assign(title=lambda x: x["title"].str.strip())
        d = d[d["title"].str.len() > 0].drop_duplicates("title")
        usados = {t for p in partes for t in p["title"]}  # a mesma manchete pode citar dois ativos: anota uma vez so
        d = d[~d["title"].isin(usados)]
        pool = d.sample(min(len(d), 8 * cota), random_state=SEED).reset_index(drop=True)
        pool = pd.concat([pool, classificar(pool["title"].tolist(), modelo_de(ativo))], axis=1)
        pool["modelo"] = pool[["p_pos", "p_neg", "p_neu"]].idxmax(axis=1).map(MAPA)
        # um terco por classe prevista; se faltar numa classe, completa com as outras
        esc = pd.concat([g.head(cota // 3) for _, g in pool.groupby("modelo")])
        esc = pd.concat([esc, pool.drop(esc.index).head(cota - len(esc))])
        partes.append(esc.assign(ativo=ativo))
    am = ordem_por_prefixo(pd.concat(partes).reset_index(drop=True), SEED).reset_index(drop=True)
    am.insert(0, "id", range(1, len(am) + 1))
    am["sobreposicao"] = am["id"] <= N_SOBREPOSICAO  # o prefixo: concordancia mensuravel desde o inicio

    DIR.mkdir(parents=True, exist_ok=True)
    am[["id", "ativo", "modelo", "p_pos", "p_neg", "p_neu", "em_titulo", "sobreposicao", "url", "title"]].to_csv(
        DIR / "gabarito.csv", index=False, encoding="utf-8")
    planilha(am, DIR / f"{ANOTADORES[0]}.xlsx",
             f"no mínimo as {N_MIN_PRINCIPAL} primeiras; as {len(am)} se der (~40 s por manchete)")
    for k, nome in enumerate(ANOTADORES[1:], start=1):
        planilha(ordem_por_prefixo(am[am["sobreposicao"]], SEED + k), DIR / f"{nome}.xlsx",
                 f"no mínimo as {N_MIN_OUTROS} primeiras; as {N_SOBREPOSICAO} se der (~40 s por manchete)")
    print(f"{len(am)} manchetes; sobreposicao de {am['sobreposicao'].sum()}. Planilhas em {DIR}")
    print(am.groupby("ativo")["modelo"].value_counts().unstack(fill_value=0))


def alfa_krippendorff(tabela):
    """Alfa nominal para N anotadores com faltantes. tabela: DataFrame itens x anotadores (NaN = nao anotou)."""
    o = Counter()
    for _, linha in tabela.iterrows():
        v = linha.dropna().tolist()
        m = len(v)
        if m < 2:
            continue
        for a, b in itertools.permutations(range(m), 2):
            o[(v[a], v[b])] += 1 / (m - 1)
    cats = sorted({c for par in o for c in par})
    n_c = {c: sum(o[(c, k)] for k in cats) for c in cats}
    n = sum(n_c.values())
    do = sum(w for (c, k), w in o.items() if c != k) / n
    de = sum(n_c[c] * n_c[k] for c in cats for k in cats if c != k) / (n * (n - 1))
    return 1 - do / de


def ic_bootstrap(h, m, reps=2000):
    """IC de 95% (percentil) do kappa e da acuracia, reamostrando os itens."""
    rng = np.random.default_rng(SEED)
    h, m = np.asarray(h), np.asarray(m)
    k, a = [], []
    for _ in range(reps):
        i = rng.integers(0, len(h), len(h))
        k.append(cohen_kappa_score(h[i], m[i]) if len(set(h[i]) | set(m[i])) > 1 else np.nan)
        a.append(np.mean(h[i] == m[i]))
    q = lambda x: np.nanpercentile(x, [2.5, 97.5])
    (ki, ks), (ai, as_) = q(k), q(a)
    return {"kappa_IC95_inf": ki, "kappa_IC95_sup": ks, "acuracia_IC95_inf": ai, "acuracia_IC95_sup": as_}


def pesos_populacao(d):
    """A amostra tem ~1/3 de cada classe prevista; o corpus nao. Peso = P(ativo, classe) no corpus do idioma /
    P(ativo, classe) na amostra, para estimar a acuracia na populacao de manchetes."""
    from config import PROCESSED_DIR
    pop = pd.concat([pd.read_parquet(PROCESSED_DIR / f"sentimento_{a}.parquet", columns=["p_pos", "p_neg", "p_neu"])
                     .idxmax(axis=1).map(MAPA).to_frame("modelo").assign(ativo=a) for a in d["ativo"].unique()])
    p_pop = pop.groupby(["ativo", "modelo"]).size() / len(pop)
    p_am = d.groupby(["ativo", "modelo"]).size() / len(d)
    return d.set_index(["ativo", "modelo"]).index.map(lambda c: p_pop.get(c, 0) / p_am[c]).values


def avaliar():
    gab = pd.read_csv(DIR / "gabarito.csv")
    rot = {}
    for nome in ANOTADORES:
        arq = DIR / f"{nome}.xlsx"
        if arq.exists():
            rot[nome] = ler_rotulos(arq)
    tab = pd.DataFrame(rot).reindex(gab["id"])
    invalidos = ~tab.isin(ROTULOS + [np.nan]) & tab.notna()
    assert not invalidos.any().any(), f"rotulos invalidos: {tab[invalidos.any(axis=1)]}"
    print("anotadas por anotador:", tab.notna().sum().to_dict())

    sob = tab[tab.notna().sum(axis=1) >= 2]
    if len(sob) and tab.shape[1] >= 2:
        print(f"\n== concordancia entre humanos (n={len(sob)} itens com >= 2 anotacoes)")
        for a, b in itertools.combinations(tab.columns, 2):
            par = tab[[a, b]].dropna()
            if len(par):
                print(f"  kappa {a} x {b}: {cohen_kappa_score(par[a], par[b]):.3f} (n={len(par)})")
        print(f"  alfa de Krippendorff (todos): {alfa_krippendorff(sob):.3f}")

    def maioria(linha):
        v = linha.dropna()
        if v.empty:
            return np.nan
        top = v.value_counts()
        return top.index[0] if (top == top.iloc[0]).sum() == 1 else v.get(ANOTADORES[0], top.index[0])

    gab["humano"] = tab.apply(maioria, axis=1).values
    g = gab.dropna(subset=["humano"])
    print(f"\n== 'na' (nao e sobre o ativo) — precisao da selecao de documentos")
    print(g.groupby("ativo")["humano"].apply(lambda s: f"{np.mean(s == 'na'):.0%} de {len(s)}").to_string())
    print(g.groupby(["ativo", "em_titulo"])["humano"].apply(lambda s: f"{np.mean(s == 'na'):.0%}").unstack().to_string())
    v = g[g["humano"] != "na"].assign(idioma=lambda d: d["ativo"].map(
        lambda a: "PT" if TODOS_ATIVOS[a]["tipo"] == "acao" else "EN"))
    metricas = []
    for idioma, d in v.groupby("idioma"):
        print(f"\n== modelo x gabarito humano — {idioma} (n={len(d)})  "
              f"kappa = {cohen_kappa_score(d['humano'], d['modelo']):.3f}")
        print(classification_report(d["humano"], d["modelo"], digits=3, zero_division=0))
        print(pd.DataFrame(confusion_matrix(d["humano"], d["modelo"], labels=["neg", "neu", "pos"]),
                           index=["h_neg", "h_neu", "h_pos"], columns=["m_neg", "m_neu", "m_pos"]))
        rep = classification_report(d["humano"], d["modelo"], output_dict=True, zero_division=0)
        w = pesos_populacao(d)
        metricas.append({"idioma": idioma, "comparacao": "modelo x gabarito", "n": len(d),
                         "kappa": cohen_kappa_score(d["humano"], d["modelo"]), "acuracia": rep["accuracy"],
                         "f1_macro": rep["macro avg"]["f1-score"], "precisao_neg": rep["neg"]["precision"],
                         "recall_neg": rep["neg"]["recall"],
                         "acuracia_reponderada": np.average(d["humano"] == d["modelo"], weights=w),
                         **ic_bootstrap(d["humano"], d["modelo"])})
        # o gabarito, com 2 anotadores, e o principal sempre que discordam: compara tambem com cada um e entre eles
        t = tab.loc[d["id"].values]
        for nome in [c for c in tab.columns if t[c].notna().any()]:
            par = pd.DataFrame({"h": t[nome].values, "m": d["modelo"].values}).dropna()
            par = par[par["h"] != "na"]
            metricas.append({"idioma": idioma, "comparacao": f"modelo x {nome}", "n": len(par),
                             "kappa": cohen_kappa_score(par["h"], par["m"]), "acuracia": (par["h"] == par["m"]).mean(),
                             **ic_bootstrap(par["h"], par["m"])})
        humanos = t.dropna(axis=1, how="all").dropna()
        humanos = humanos[(humanos != "na").all(axis=1)]
        if humanos.shape[1] == 2 and len(humanos):
            a, b = humanos.columns
            metricas.append({"idioma": idioma, "comparacao": f"{a} x {b}", "n": len(humanos),
                             "kappa": cohen_kappa_score(humanos[a], humanos[b]),
                             "acuracia": (humanos[a] == humanos[b]).mean(), **ic_bootstrap(humanos[a], humanos[b])})
    metricas = pd.DataFrame(metricas)
    print("\n", metricas.round(3).to_string(index=False))
    metricas.to_csv(RESULTS_DIR / "validacao_metricas.csv", index=False)
    gab.to_csv(RESULTS_DIR / "validacao_gabarito_final.csv", index=False)


if __name__ == "__main__":
    {"amostrar": amostrar, "refazer": refazer, "avaliar": avaliar}[sys.argv[1]]()
