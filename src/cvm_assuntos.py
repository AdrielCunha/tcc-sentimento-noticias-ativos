"""Tipos de fato relevante por empresa, a partir do campo `assunto` da base IPE (banca simulada: "rotineiros"
precisava de numero). Classificacao por palavras-chave, na ordem abaixo; o primeiro tipo que casa vale.

Saida: data/results/cvm_assuntos.csv

    python src/cvm_assuntos.py
"""
import re

import pandas as pd

from config import PROCESSED_DIR, RESULTS_DIR

TIPOS = [("remuneração aos acionistas", r"remunera|dividend|juros sobre (o )?capital|JCP|proventos|bonifica"),
         ("governo e órgãos públicos", r"minist|of[ií]cio|governo|CARF|ANP|TCU|STF|subven"),
         ("projeções, produção e resultados", r"proje[cç]|produ|reserva|resultado|guidance|meta|plano (de neg|estrat)"),
         ("venda, compra ou cessão de ativos", r"\bvend|aliena|desinvest|cess[aã]o|aquisi|compra|incorpora|polo|campo|particip"),
         ("governança (diretoria, conselho, presidente)",
          r"presidente|diretor|conselh|administra|indica|candidat|elei|governan|assembl|comit"),
         ("captação (notas, títulos, ofertas)", r"notas comerciais|t[ií]tulos|bookbuilding|emiss[aã]o|oferta"),
         ]


def tipo(assunto):
    for nome, padrao in TIPOS:
        if re.search(padrao, assunto, re.I):
            return nome
    return "outros"


assert tipo("Petrobras sobre pagamento de dividendos") == TIPOS[0][0]
assert tipo("Petrobras sobre venda de sua participação na Deten") == TIPOS[3][0]

c = pd.read_parquet(PROCESSED_DIR / "sentimento_cvm.parquet")
c["tipo"] = c["assunto"].fillna("").map(tipo)
c["classe"] = c[["p_pos", "p_neg", "p_neu"]].idxmax(axis=1).str[2:]
tab = c.groupby(["ativo", "tipo"]).size().unstack(0, fill_value=0)
tab.loc["total"] = tab.sum()
pct = (100 * tab / tab.loc["total"]).round(1)
saida = tab.astype(str) + " (" + pct.astype(str) + "%)"
c.groupby(["ativo", "tipo"]).size().rename("n").reset_index().to_csv(RESULTS_DIR / "cvm_assuntos.csv", index=False)
c[["ativo", "data", "tipo", "classe", "assunto"]].to_csv(RESULTS_DIR / "cvm_assuntos_detalhe.csv", index=False)
pd.set_option("display.width", 200)
print(saida.to_string())
print("\nclasse prevista por tipo (todas as empresas):")
print(pd.crosstab(c["tipo"], c["classe"]).to_string())
