"""Fase 4.4 (reduzida para o prazo) — validacao humana do classificador, com ate 3 anotadores.

    python src/validacao.py amostrar   -> data/results/anotacao/*.xlsx (uma planilha por anotador) + gabarito.csv
    python src/validacao.py avaliar    -> concordancia entre anotadores + desempenho do modelo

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
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation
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


INSTRUCOES = """COMO ANOTAR (leia antes de começar — leva 3 minutos)

Faça NA ORDEM das linhas, de cima para baixo. Pode parar e continuar depois quando quiser: cada linha
feita já conta, e a ordem foi montada para que qualquer trecho inicial seja uma amostra equilibrada.
META: __META__

Para cada manchete, escolha na coluna "rotulo" (lista suspensa) UMA opção:
  pos = a manchete é BOA para quem tem o ativo (a ação da empresa, ou a criptomoeda)
  neg = a manchete é RUIM para quem tem o ativo
  neu = informativa, sem lado claro
  na  = a manchete NÃO é sobre o ativo (a empresa só aparece de passagem, ou o assunto é outro)

Ponto de vista: imagine que você tem o ativo da coluna "ativo" (PETR4 = Petrobras, ITUB4 = Itaú,
VALE3 = Vale, BTC = Bitcoin, ETH = Ethereum). Lendo SÓ a manchete, ela sugere algo bom, ruim ou nada?

Regras:
1. Julgue só pela manchete. Não pesquise a notícia.
2. Lado bom e lado ruim na mesma manchete: escolha o que predomina. Se ficar equilibrado: neu.
3. Previsão também conta: "Bitcoin pode chegar a US$ 100 mil" = pos; "analistas temem queda" = neg.
4. Pergunta ou análise sem direção ("Bitcoin price analysis", "o que esperar da Petrobras") = neu.
5. Se a empresa não é o assunto da manchete, use na — mesmo que ela seja citada.
6. Não existe resposta certa. Use seu julgamento e seja consistente do começo ao fim.
7. Não converse com os outros anotadores sobre as respostas até todos terminarem.
8. Dúvida? Escolha a melhor opção e, se quiser, escreva na coluna "observacao".

Exemplos:
  PETR4  "Petrobras tem lucro recorde no trimestre"                         -> pos
  PETR4  "Petrobras é multada em R$ 1 bilhão pelo Ibama"                    -> neg
  PETR4  "Petrobras divulga calendário de resultados de 2025"               -> neu
  PETR4  "'Ficha limpa é uma grande lei', afirma leitor"                    -> na
  ITUB4  "Itaú anuncia dividendos extraordinários"                          -> pos
  ITUB4  "MPT abre inquérito sobre financeira de Magalu e Itaú"             -> neg
  BTC    "Bitcoin crashes 20% as exchange collapses"                        -> neg
  BTC    "Bitcoin rallies to new all-time high"                             -> pos
  BTC    "Bitcoin price today: BTC trades at $96,000"                       -> neu
  ETH    "BlackRock buys $276 million worth of Ethereum"                    -> pos
"""


def planilha(df, caminho, meta):
    wb = Workbook()
    ins = wb.active
    ins.title = "instrucoes"
    for linha in INSTRUCOES.replace("__META__", meta).splitlines():
        ins.append([linha])
    ins.column_dimensions["A"].width = 110
    ins["A1"].font = Font(bold=True)
    ws = wb.create_sheet("anotacao")
    wb.active = 1
    ws.append(["id", "ativo", "manchete", "rotulo", "observacao"])
    for r in df.itertuples():
        ws.append([r.id, r.ativo, r.title, None, None])
    dv = DataValidation(type="list", formula1=f'"{",".join(ROTULOS)}"', allow_blank=True,
                        error="Use pos, neg, neu ou na", showErrorMessage=True)
    ws.add_data_validation(dv)
    dv.add(f"D2:D{len(df) + 1}")
    for col, larg in zip("ABCDE", (6, 8, 95, 10, 30)):
        ws.column_dimensions[col].width = larg
    for c in ws[1]:
        c.font = Font(bold=True)
    for linha in ws.iter_rows(min_row=2, min_col=3, max_col=3):
        linha[0].alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    wb.save(caminho)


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


def avaliar():
    gab = pd.read_csv(DIR / "gabarito.csv")
    rot = {}
    for nome in ANOTADORES:
        arq = DIR / f"{nome}.xlsx"
        if arq.exists():
            x = pd.read_excel(arq, sheet_name="anotacao").dropna(subset=["rotulo"])
            rot[nome] = x.set_index("id")["rotulo"].str.strip().str.lower()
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
    for idioma, d in v.groupby("idioma"):
        print(f"\n== modelo x gabarito humano — {idioma} (n={len(d)})  "
              f"kappa = {cohen_kappa_score(d['humano'], d['modelo']):.3f}")
        print(classification_report(d["humano"], d["modelo"], digits=3, zero_division=0))
        print(pd.DataFrame(confusion_matrix(d["humano"], d["modelo"], labels=["neg", "neu", "pos"]),
                           index=["h_neg", "h_neu", "h_pos"], columns=["m_neg", "m_neu", "m_pos"]))
    gab.to_csv(RESULTS_DIR / "validacao_gabarito_final.csv", index=False)


if __name__ == "__main__":
    {"amostrar": amostrar, "avaliar": avaliar}[sys.argv[1]]()
