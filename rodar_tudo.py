"""Roda o pipeline na ordem certa.

    python rodar_tudo.py                 # analises, a partir de data/processed (minutos)
    python rodar_tudo.py --sentimento    # + FinBERT sobre data/raw/gkg_*.parquet (~3 h em CPU)
    python rodar_tudo.py --coletar --projeto ID_DO_PROJETO_GCP   # + coleta completa (BigQuery: ~0,42 TB lidos)
"""
import argparse
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"

ap = argparse.ArgumentParser()
ap.add_argument("--coletar", action="store_true")
ap.add_argument("--sentimento", action="store_true")
ap.add_argument("--projeto", help="projeto do Google Cloud, exigido por --coletar")
a = ap.parse_args()
if a.coletar and not a.projeto:
    ap.error("--coletar exige --projeto")

etapas = []
if a.coletar:
    etapas += [["coletar_precos.py"], ["coletar_cvm.py"], ["coletar_bigquery.py", "--projeto", a.projeto]]
if a.coletar or a.sentimento:
    etapas += [["sentimento.py"]]
etapas += [["indice.py"], ["analise_series.py"], ["analise_series.py", "--autoteste"], ["estudo_eventos.py"],
           ["volume_volatilidade.py"], ["descritivas.py"], ["maiores_movimentos.py"], ["figuras.py"]]

for etapa in etapas:
    print(f"\n=== {' '.join(etapa)}", flush=True)
    subprocess.run([sys.executable, str(SRC / etapa[0]), *etapa[1:]], cwd=SRC.parent, check=True)
