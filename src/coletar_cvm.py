"""Fase 2.3 — fatos relevantes da CVM (eventos EXOGENOS do OE4; GUIA §15).

Fonte: dados abertos da CVM, base IPE (dados.cvm.gov.br/dados/CIA_ABERTA/DOC/IPE/DADOS/), um CSV por ano.
Filtro: Categoria == "Fato Relevante" das tres empresas. Reapresentacoes do mesmo documento contam uma vez,
na PRIMEIRA data de entrega — e quando o mercado soube.

ATENCAO (alinhamento): Data_Entrega nao traz hora. Fato relevante costuma sair fora do pregao, entao o
evento pode ter sido precificado em t ou t+1. O estudo de eventos tem que usar CAR[0,+1], nunca so t=0.

Saida: data/raw/cvm_fatos_relevantes.csv

    python src/coletar_cvm.py
"""
import io
import urllib.request
import zipfile

import pandas as pd

from config import PERIODO_FIM, PERIODO_INICIO, RAW_DIR

CNPJ = {"33.000.167/0001-01": "PETR4", "33.592.510/0001-54": "VALE3", "60.872.504/0001-23": "ITUB4"}
URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/IPE/DADOS/ipe_cia_aberta_{}.zip"

partes = []
for ano in range(int(PERIODO_INICIO[:4]), int(PERIODO_FIM[:4]) + 1):
    zbytes = urllib.request.urlopen(URL.format(ano), timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(zbytes)) as z:
        df = pd.read_csv(z.open(f"ipe_cia_aberta_{ano}.csv"), sep=";", encoding="latin1", dtype=str)
    df = df[df["CNPJ_Companhia"].isin(CNPJ) & (df["Categoria"] == "Fato Relevante")]
    partes.append(df)
    print(f"{ano}: {len(df)} linhas")

df = pd.concat(partes)
df["ativo"] = df["CNPJ_Companhia"].map(CNPJ)
df["Data_Entrega"] = pd.to_datetime(df["Data_Entrega"])
df["Assunto"] = df["Assunto"].fillna("").str.strip()
# o mesmo fato reapresentado gera nova linha (Versao 2, 3...) — fica a primeira entrega
df = (df.sort_values("Data_Entrega")
        .drop_duplicates(["ativo", "Data_Referencia", "Assunto"], keep="first"))
df = df[(df["Data_Entrega"] >= PERIODO_INICIO) & (df["Data_Entrega"] <= PERIODO_FIM)]
df = df.rename(columns={"Data_Entrega": "data", "Assunto": "assunto", "Link_Download": "link"})
df = df[["data", "ativo", "assunto", "Data_Referencia", "Versao", "link"]].sort_values(["ativo", "data"])

RAW_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(RAW_DIR / "cvm_fatos_relevantes.csv", index=False)
print(df.groupby("ativo").agg(fatos=("data", "size"), dias_distintos=("data", "nunique")))
