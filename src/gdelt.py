"""Cliente minimo da GDELT DOC 2.0 API, com a paciencia que o rate limit exige (GUIA §14).

Padrao reaproveitado de D:/JEV/_archive/gdelt_backfill.py, que ja aguentou milhares de chamadas.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request

from config import GDELT_ESPERA_S

URL = "https://api.gdeltproject.org/api/v2/doc/doc?"


def consultar(query, mode, inicio, fim, **extra):
    """Uma chamada. `inicio`/`fim` sao datetime UTC. Devolve o JSON decodificado ({} se vazio)."""
    params = {"query": query, "mode": mode, "format": "json",
              "startdatetime": inicio.strftime("%Y%m%d%H%M%S"), "enddatetime": fim.strftime("%Y%m%d%H%M%S"), **extra}
    url = URL + urllib.parse.urlencode(params)
    for tentativa in range(30):
        # o limite e cumulativo: espaco fixo entre TODAS as chamadas, e espera longa depois de um 429
        time.sleep(GDELT_ESPERA_S if tentativa == 0 else min(90 * 2 ** (tentativa - 1), 900))
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (TCC UNIFEI)"})
            corpo = urllib.request.urlopen(req, timeout=90).read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            print(f"  429 (tentativa {tentativa + 1}/30)", flush=True)
            continue
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"  falha de rede ({e})", flush=True)
            continue
        if "limit requests" in corpo[:200]:  # o bloqueio as vezes vem com HTTP 200 e texto puro
            print(f"  bloqueio com HTTP 200 (tentativa {tentativa + 1}/30)", flush=True)
            continue
        if not corpo.strip().startswith("{"):
            # janela vazia devolve corpo vazio; erro de sintaxe devolve texto puro — este tem que aparecer
            if corpo.strip():
                raise ValueError(f"GDELT recusou a consulta: {corpo.strip()[:200]}")
            return {}
        return json.loads(corpo)
    raise RuntimeError("GDELT continuou devolvendo 429 por 30 tentativas")
