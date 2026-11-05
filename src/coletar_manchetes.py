"""Fase 2.2b — manchetes do GDELT (artlist) para o FinBERT. Retomavel.

Desenho HIBRIDO (decidido em 03/11/2026, com 9 dias ate a entrega):
- janela fixa por ativo, dimensionada pelo volume medio (GUIA §17) para caber no teto de 250 na maioria dos dias.
- ACOES: coleta COMPLETA — janela que bate o teto e dividida ao meio, recursivamente, ate 1 h. Custa ~1.300
  chamadas no total; as acoes sao o nucleo em portugues do trabalho.
- CRIPTO: coleta AMOSTRADA — janela que bate o teto fica com a amostra de 250. Refatiar o BTC (365 art/dia,
  pico de 1.834) custaria ~5.000 chamadas a mais (~1,5 dia) e nao muda a MEDIA diaria de sentimento, que com
  ~125 manchetes/dia ja tem erro-padrao desprezivel. A contagem diaria completa vem da timeline, nao daqui.
- A janela que continuar truncada e marcada (`truncada`); a taxa vai para o artigo como limitacao.
- sort=hybridrel: se truncar, os 250 que ficam sao os mais relevantes, nao os mais recentes
  (datedesc concentraria a amostra no fim da janela e distorceria o indice diario).

Custo: ~3.000 chamadas x >=10s => ~9-14 h sem bloqueio. Rodar UMA instancia so (rate limit cumulativo).
Retomada: cada janela concluida vira uma linha em data/raw/manchetes/<ATIVO>.jsonl; ao reiniciar, pula as feitas.

    python src/coletar_manchetes.py [ATIVO ...]
"""
import json
import sys
from datetime import datetime, timedelta

from config import GDELT_MAX_RECORDS, PERIODO_FIM, PERIODO_INICIO, RAW_DIR, TODOS_ATIVOS
from gdelt import consultar

# dias por janela — volume medio/dia medido em 20/08: BTC 365, PETR4 46, ITUB4 16,5, VALE3 1,0
JANELA_DIAS = {"PETR4": 3, "ITUB4": 7, "BTC": 2, "ETH": 2, "VALE3": 7}
CAMPOS = ("url", "title", "seendate", "domain", "language", "sourcecountry")
MENOR_JANELA = timedelta(hours=1)


def coletar(query, inicio, fim, refatiar):
    """Devolve (artigos, truncada). Com refatiar, divide ao meio enquanto bater o teto."""
    arts = consultar(query, "artlist", inicio, fim, maxrecords=GDELT_MAX_RECORDS, sort="hybridrel").get("articles", [])
    if len(arts) < GDELT_MAX_RECORDS or not refatiar or fim - inicio <= MENOR_JANELA:
        return arts, len(arts) >= GDELT_MAX_RECORDS
    meio = inicio + (fim - inicio) / 2
    a1, t1 = coletar(query, inicio, meio, refatiar)
    a2, t2 = coletar(query, meio, fim, refatiar)
    return a1 + a2, t1 or t2

DIR = RAW_DIR / "manchetes"
DIR.mkdir(parents=True, exist_ok=True)
fim_total = datetime.fromisoformat(PERIODO_FIM) + timedelta(days=1)

for ativo in sys.argv[1:] or ["PETR4", "ITUB4", "BTC", "ETH", "VALE3"]:  # series do OE3 primeiro
    arq = DIR / f"{ativo}.jsonl"
    feitas = {json.loads(l)["inicio"] for l in arq.open(encoding="utf-8")} if arq.exists() else set()
    passo = timedelta(days=JANELA_DIAS[ativo])
    inicio = datetime.fromisoformat(PERIODO_INICIO)
    n_jan = n_art = 0
    while inicio < fim_total:
        fim = min(inicio + passo, fim_total)
        if inicio.isoformat() not in feitas:
            arts, truncada = coletar(TODOS_ATIVOS[ativo]["query_gdelt"], inicio, fim,
                                     refatiar=TODOS_ATIVOS[ativo]["tipo"] == "acao")
            linha = {"inicio": inicio.isoformat(), "fim": fim.isoformat(), "n": len(arts), "truncada": truncada,
                     "artigos": [{k: a.get(k) for k in CAMPOS} for a in arts]}
            with arq.open("a", encoding="utf-8") as f:
                f.write(json.dumps(linha, ensure_ascii=False) + "\n")
            n_jan, n_art = n_jan + 1, n_art + len(arts)
            print(f"{ativo} {inicio:%Y-%m-%d}: {len(arts):3d}{'  TRUNCADA' if linha['truncada'] else ''}", flush=True)
        inicio = fim
    print(f"== {ativo} concluido: {n_jan} janelas novas, {n_art} manchetes", flush=True)
