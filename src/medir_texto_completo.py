"""Item 2.7 das licoes: numeros medidos para a decisao de classificar o TITULO, e nao a noticia inteira.

  (a) URLs distintas no corpus
  (b) amostra aleatoria de URLs: quantas ainda respondem hoje (HEAD; GET se o servidor recusa HEAD)
      categorias: acessivel | removida (404/410) | redirecionada para a pagina inicial | bloqueada
      (401/403/429/451: anti-robo ou login) | outro codigo | sem resposta (DNS, conexao, tempo esgotado)
      Paywall que devolve 200 com o texto cortado NAO e detectavel por aqui: conta como acessivel.
  (c) nas acessiveis: tamanho do texto da pagina (<p>) em tokens do proprio FinBERT, % acima de 512
  (d) custo do FinBERT: o mesmo lote truncado em 64 (como no trabalho) e em 512 tokens

    python src/medir_texto_completo.py            # (a)-(c), ~20-30 min, quase todo espera de rede
    python src/medir_texto_completo.py --so-custo # (d), alguns minutos de CPU; rodar com a maquina livre

Saida: data/results/texto_completo_*.csv
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from huggingface_hub import hf_hub_download
from tokenizers import BertWordPieceTokenizer

from config import (MODELO_SENTIMENTO_EN, MODELO_SENTIMENTO_PT, PROCESSED_DIR, RESULTS_DIR, SEED, TODOS_ATIVOS)

N_AMOSTRA = 1000
N_TEXTOS = 150          # paginas baixadas para medir o tamanho do texto
PARALELO = 16
TEMPO = (5, 10)         # segundos para conectar e para ler
CABECALHO = {"User-Agent": "Mozilla/5.0 (compatible; pesquisa-academica-tcc)"}
rng = np.random.default_rng(SEED)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def modelo(ativo):
    return MODELO_SENTIMENTO_PT if TODOS_ATIVOS[ativo]["tipo"] == "acao" else MODELO_SENTIMENTO_EN


def tokenizador(nome):
    """WordPiece do proprio modelo, sem passar pelo torch (so o vocabulario). O FinBERT em ingles e
    minusculo (bert-base-uncased); o PT-BR (BERTimbau) diferencia maiusculas."""
    return BertWordPieceTokenizer(hf_hub_download(nome, "vocab.txt"), lowercase=nome == MODELO_SENTIMENTO_EN)


def situacao(url):
    """(categoria, codigo HTTP, url final)."""
    try:
        r = requests.head(url, headers=CABECALHO, timeout=TEMPO, allow_redirects=True)
        if r.status_code in (405, 501) or r.status_code >= 500:
            r = requests.get(url, headers=CABECALHO, timeout=TEMPO, allow_redirects=True, stream=True)
            r.close()
    except requests.RequestException:
        return "sem_resposta", None, None
    caminho_original, final = urlparse(url).path.strip("/"), urlparse(r.url).path.strip("/")
    if r.status_code in (404, 410):
        return "removida", r.status_code, r.url
    if r.status_code in (401, 403, 429, 451):
        return "bloqueada", r.status_code, r.url
    if 200 <= r.status_code < 300:
        # "soft 404": a materia sumiu e o portal manda para a capa
        return ("redirecionada_inicio" if caminho_original and not final else "acessivel"), r.status_code, r.url
    return "outro_codigo", r.status_code, r.url


def custo():
    """Segundos por 1.000 textos com truncamento em 64 e em 512 tokens, mesmos textos, mesmo lote."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    s = pd.read_parquet(PROCESSED_DIR / "sentimento_BTC.parquet", columns=["title"])
    titulos = s["title"].drop_duplicates().sample(4000, random_state=SEED).tolist()
    tok = AutoTokenizer.from_pretrained(MODELO_SENTIMENTO_EN)
    mod = AutoModelForSequenceClassification.from_pretrained(MODELO_SENTIMENTO_EN).eval()
    # textos longos de verdade: titulos reais concatenados ate passar de 512 tokens
    longos = [" ".join(titulos[i:i + 40]) for i in range(0, 40 * 64, 40)]
    linhas = []
    for max_len in (64, 512):
        lote = longos[:64]
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(0, len(lote), 16):
                mod(**tok(lote[i:i + 16], truncation=True, max_length=max_len, padding=True, return_tensors="pt"))
        seg = time.perf_counter() - t0
        linhas.append({"max_length": max_len, "textos": len(lote), "segundos": seg,
                       "seg_por_1000": 1000 * seg / len(lote), "threads": torch.get_num_threads()})
    d = pd.DataFrame(linhas)
    d["vezes_mais_lento"] = d["seg_por_1000"] / d["seg_por_1000"].iloc[0]
    d.to_csv(RESULTS_DIR / "texto_completo_custo.csv", index=False)
    print(d.round(2).to_string(index=False))


if "--so-custo" in sys.argv:
    custo()
    sys.exit()

# (a)
partes = []
for ativo in TODOS_ATIVOS:
    s = pd.read_parquet(PROCESSED_DIR / f"sentimento_{ativo}.parquet", columns=["url", "data", "title"])
    partes.append(s.assign(ativo=ativo))
docs = pd.concat(partes)
urls = docs.drop_duplicates("url")
print(f"(a) {len(docs)} documentos, {urls['url'].nunique()} URLs distintas, "
      f"{docs['title'].nunique()} titulos distintos")

# (b)
amostra = urls.sample(N_AMOSTRA, random_state=SEED).reset_index(drop=True)
# em paralelo: a amostra cai em centenas de dominios diferentes, e o tempo e quase todo espera de rede
with ThreadPoolExecutor(PARALELO) as ex:
    situacoes = list(ex.map(situacao, amostra["url"]))
# 429 pode ser efeito do proprio acesso paralelo ao mesmo dominio: segunda tentativa, em serie e devagar
for i, (cat, cod, final) in enumerate(situacoes):
    if cod == 429:
        time.sleep(2)
        situacoes[i] = situacao(amostra.at[i, "url"])
res = pd.DataFrame([{"url": linha["url"], "ativo": linha["ativo"], "ano": linha["data"].year,
                     "dominio": urlparse(linha["url"]).netloc.removeprefix("www."), "categoria": cat,
                     "codigo": cod, "url_final": final}
                    for (_, linha), (cat, cod, final) in zip(amostra.iterrows(), situacoes)])
res["idioma"] = res["ativo"].map(lambda a: "pt" if TODOS_ATIVOS[a]["tipo"] == "acao" else "en")
res.to_csv(RESULTS_DIR / "texto_completo_urls.csv", index=False)
resumo = pd.concat([res["categoria"].value_counts(normalize=True).rename("tudo"),
                    *[g["categoria"].value_counts(normalize=True).rename(str(k))
                      for k, g in res.groupby("ano")],
                    *[g["categoria"].value_counts(normalize=True).rename(k) for k, g in res.groupby("idioma")]],
                   axis=1).fillna(0)
resumo.to_csv(RESULTS_DIR / "texto_completo_resumo.csv")
print("\n(b) situacao das URLs (fracao):\n", resumo.round(3).to_string())

# (c)
def texto_da_pagina(url):
    try:
        r = requests.get(url, headers=CABECALHO, timeout=TEMPO)
    except requests.RequestException:
        return None
    return " ".join(p.get_text(" ", strip=True) for p in BeautifulSoup(r.text, "html.parser").find_all("p"))


acessiveis = res[res["categoria"] == "acessivel"].head(N_TEXTOS)
with ThreadPoolExecutor(PARALELO) as ex:
    textos = list(ex.map(texto_da_pagina, acessiveis["url"]))
toks = {m: tokenizador(m) for m in (MODELO_SENTIMENTO_PT, MODELO_SENTIMENTO_EN)}
medidas = pd.DataFrame([{"url": linha["url"], "idioma": linha["idioma"], "caracteres": len(texto),
                         "tokens": len(toks[modelo(linha["ativo"])].encode(texto).ids)}
                        for (_, linha), texto in zip(acessiveis.iterrows(), textos) if texto is not None])
medidas.to_csv(RESULTS_DIR / "texto_completo_tokens.csv", index=False)
print("\n(c) tokens do texto da pagina:\n", medidas.groupby("idioma")["tokens"]
      .agg(["count", "median", lambda t: (t > 512).mean()]).rename(columns={"<lambda_0>": "acima_512"})
      .round(2).to_string())
