"""Fase 4.1 — classifica cada manchete distinta e guarda a distribuicao COMPLETA (pos/neg/neu), nao o argmax.

Duas armadilhas verificadas em 03/11/2026 (teste de sanidade):
- ordem dos rotulos e 0=POSITIVE,1=NEGATIVE,2=NEUTRAL nos dois modelos -> ler por NOME, nunca por posicao;
- lucas-leme/FinBERT-PT-BR vem com problem_type=multi_label_classification, entao o pipeline aplica
  SIGMOID e as tres "probabilidades" nao somam 1. function_to_apply="softmax" e obrigatorio.

Entrada: data/raw/gkg_<ATIVO>.parquet  +  data/raw/cvm_fatos_relevantes.csv (campo assunto)
Saida:   data/processed/sentimento_<ATIVO>.parquet  (uma linha por manchete, com p_pos/p_neg/p_neu)
         data/processed/sentimento_cvm.parquet

    python src/sentimento.py [ATIVO ...]
"""
import sys

import pandas as pd
import torch
from transformers import pipeline

from config import (MODELO_SENTIMENTO_EN, MODELO_SENTIMENTO_PT, PROCESSED_DIR, RAW_DIR, SEED, TODOS_ATIVOS)

torch.manual_seed(SEED)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
_modelos = {}


def classificar(titulos, modelo):
    if modelo not in _modelos:
        _modelos[modelo] = pipeline("text-classification", model=modelo, top_k=None,
                                    function_to_apply="softmax", truncation=True, max_length=64)
    unicos = list(dict.fromkeys(titulos))
    saida = {}
    for i in range(0, len(unicos), 256):
        lote = unicos[i:i + 256]
        for t, r in zip(lote, _modelos[modelo](lote, batch_size=64)):
            saida[t] = {d["label"].lower(): d["score"] for d in r}
        print(f"  {min(i + 256, len(unicos))}/{len(unicos)}", flush=True)
    probs = pd.DataFrame([saida[t] for t in titulos])
    assert ((probs.sum(axis=1) - 1).abs() < 1e-3).all(), "probabilidades nao somam 1 — softmax nao aplicado"
    return probs.rename(columns={"positive": "p_pos", "negative": "p_neg", "neutral": "p_neu"})


def modelo_de(ativo):
    return MODELO_SENTIMENTO_PT if TODOS_ATIVOS[ativo]["tipo"] == "acao" else MODELO_SENTIMENTO_EN


def main():
    for ativo in sys.argv[1:] or list(TODOS_ATIVOS):
        arq = RAW_DIR / f"gkg_{ativo}.parquet"  # rota BigQuery (coletar_bigquery.py); a DOC API ficou inviavel
        if not arq.exists():
            print(f"{ativo}: sem manchetes ainda")
            continue
        df = pd.read_parquet(arq).drop_duplicates("url").dropna(subset=["title"])
        df["title"] = df["title"].str.strip()
        df = df[df["title"].str.len() > 0].reset_index(drop=True)
        print(f"{ativo}: {len(df)} manchetes ({df['title'].nunique()} titulos distintos)")
        df = pd.concat([df, classificar(df["title"].tolist(), modelo_de(ativo))], axis=1)
        df.to_parquet(PROCESSED_DIR / f"sentimento_{ativo}.parquet", index=False)

    if not sys.argv[1:]:
        cvm = pd.read_csv(RAW_DIR / "cvm_fatos_relevantes.csv")
        cvm = cvm[cvm["assunto"].fillna("").str.len() > 0].reset_index(drop=True)
        cvm = pd.concat([cvm, classificar(cvm["assunto"].tolist(), MODELO_SENTIMENTO_PT)], axis=1)
        cvm.to_parquet(PROCESSED_DIR / "sentimento_cvm.parquet", index=False)
        print(f"CVM: {len(cvm)} fatos relevantes classificados")


if __name__ == "__main__":
    main()
