"""Fase 2.1 — precos diarios dos 5 ativos + Ibovespa (market model do estudo de eventos).

Saida: data/raw/precos.csv (formato longo: data, ativo, close, volume)

    python src/coletar_precos.py
"""
import pandas as pd
import yfinance as yf

from config import JANELA_ESTIMACAO, PERIODO_FIM, PERIODO_INICIO, RAW_DIR, TICKER_MERCADO, TODOS_ATIVOS

# o market model precisa de JANELA_ESTIMACAO pregoes ANTES do primeiro evento — ~1 ano de folga cobre
INICIO = (pd.Timestamp(PERIODO_INICIO) - pd.DateOffset(years=1)).strftime("%Y-%m-%d")
FIM = (pd.Timestamp(PERIODO_FIM) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # yfinance: fim exclusivo

tickers = {nome: a["ticker"] for nome, a in TODOS_ATIVOS.items()} | {"IBOV": TICKER_MERCADO}
partes = []
for nome, ticker in tickers.items():
    # auto_adjust=True: preco ajustado por dividendos/desdobramentos — sem isso a data-ex vira "retorno" falso
    df = yf.download(ticker, start=INICIO, end=FIM, auto_adjust=True, progress=False, multi_level_index=False)
    assert len(df) > 250, f"{ticker}: so {len(df)} linhas"
    partes.append(pd.DataFrame({"data": df.index.date, "ativo": nome, "close": df["Close"].values,
                                "volume": df["Volume"].values}))
    print(f"{nome:6s} {ticker:9s} {len(df):5d} dias  {df.index.min():%Y-%m-%d} -> {df.index.max():%Y-%m-%d}")

RAW_DIR.mkdir(parents=True, exist_ok=True)
pd.concat(partes).to_csv(RAW_DIR / "precos.csv", index=False)
print(f"(JANELA_ESTIMACAO = {JANELA_ESTIMACAO} pregoes; inicio recuado para {INICIO})")
