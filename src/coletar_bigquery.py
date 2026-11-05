"""Fase 2.2 (rota BigQuery) — manchetes, tom e volume diario a partir do GKG 2.1 do GDELT.

Por que esta rota (03/11/2026): a DOC 2.0 API do GDELT passou a recusar 60-75% das chamadas em 2026, com
bloqueios de dezenas de minutos (GitHub cyanheads/gdelt-mcp-server#44; apitube migration kit). O GKG no
BigQuery e a MESMA base do GDELT, completa e sem rate limit — sem teto de 250, sem amostragem.

Diferenca de semantica que vai para o artigo: a DOC API busca no TEXTO da noticia; o GKG nao tem o texto,
so o titulo (Extras/<PAGE_TITLE>), as organizacoes extraidas e a URL. O filtro e: termo no TITULO, ou
(acoes) a empresa reconhecida entre as ORGANIZACOES do documento. Os dois sinalizadores sao guardados.

Custo: o BigQuery cobra pelos bytes das COLUNAS lidas. O sandbox gratuito da 1 TB/mes de consulta.
`--dry-run` mede antes de gastar.

    python src/coletar_bigquery.py --projeto ID_DO_PROJETO --dry-run
    python src/coletar_bigquery.py --projeto ID_DO_PROJETO [--teste]

Saida: data/raw/gkg_<ATIVO>.parquet  e  data/raw/gdelt_timeline.csv (contagem e tom diarios, completos)
"""
import argparse
import html

import pandas as pd
import pydata_google_auth
from google.cloud import bigquery

from config import PERIODO_FIM, PERIODO_INICIO, RAW_DIR

# termos em minusculas (RE2). Acento obrigatorio em Itaú (GUIA §14) — aqui a regex aceita com e sem.
FILTROS = {
    "PETR4": {"idioma": "por", "titulo": r"petrobras|\bpetr[34]\b", "org": r"petrobras"},
    # no RE2 o \b e so ASCII: "ú" conta como nao-letra e "\bitaú\b" nunca casaria. (?:[^a-z]|$) exclui "Itaúna"
    # o GKG guarda o titulo com acento em entidade HTML ("Ita&#xFA;"): no SQL a regex aceita as duas formas;
    # no Python o titulo ja chega decodificado (html.unescape) e vale a regex limpa
    "ITUB4": {"idioma": "por", "titulo": r"\bitau\b|\bitaú(?:[^a-z]|$)|\bitub[34]\b",
              "titulo_sql": r"\bitau\b|\bita(?:ú|&#xfa;|&#xda;)(?:[^a-z]|$)|\bitub[34]\b",
              # as organizacoes saem do texto TRADUZIDO, e a traducao come o "ú": "ita unibanco holding company", "bank ita"
              "org": r"\bitau\b|\bita unibanco|\bbank ita\b"},
    "VALE3": {"idioma": "por", "titulo": r"\bvale3\b|\bvale s\.?a\b|mineradora vale|\bda vale\b",
              "org": r"\bvale s\.?a\b|companhia vale|vale do rio doce"},
    "BTC": {"idioma": "eng", "titulo": r"\bbitcoin\b|\bbtc\b", "org": None},
    "ETH": {"idioma": "eng", "titulo": r"\bethereum\b", "org": None},
}

SQL = """
WITH base AS (
  SELECT
    CAST(DATE AS STRING) AS dt,
    DocumentIdentifier AS url,
    SourceCommonName AS domain,
    SAFE_CAST(SPLIT(V2Tone, ',')[SAFE_OFFSET(0)] AS FLOAT64) AS tom,
    REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>') AS title,
    LOWER(V2Organizations) AS orgs,
    IF(TranslationInfo IS NULL OR TranslationInfo = '', 'eng', REGEXP_EXTRACT(TranslationInfo, r'srclc:(\\w+)')) AS idioma
  FROM `gdelt-bq.gdeltv2.gkg_partitioned`
  WHERE _PARTITIONTIME BETWEEN TIMESTAMP(@ini) AND TIMESTAMP(@fim)
)
SELECT * FROM base WHERE {cond}
"""


# O BigQuery cobra pelas COLUNAS lidas, nao pelas linhas: o filtro do SQL e LARGO de proposito (inclui "vale"
# generico, Bradesco/BBDC4 como substituto possivel, "crypto"), e o filtro exato por ativo roda no Python sobre
# data/raw/gkg_bruto.parquet. Refinar um filtro depois nao custa nova consulta (--offline).
SQL_LARGO = (r"(idioma = 'por' AND (REGEXP_CONTAINS(LOWER(title), r'petrobras|\bpetr[34]\b|\bitau|ita(?:ú|&#xfa;|&#xda;)"
             r"|\bitub[34]\b|\bvale\b|vale3|bradesco|\bbbdc[34]\b|ibovespa')"
             r" OR REGEXP_CONTAINS(orgs, r'petrobras|\bitau\b|unibanco|\bbank ita\b|\bvale\b|bradesco')))"
             r" OR (idioma = 'eng' AND REGEXP_CONTAINS(LOWER(title), r'bitcoin|\bbtc\b|ethereum|\beth\b|crypto'))")


def filtrar(df, ativo):
    """Filtro exato do ativo sobre o bruto. Devolve o subconjunto com os sinalizadores em_titulo / em_org."""
    f = FILTROS[ativo]
    m = df["idioma"].eq(f["idioma"])
    em_titulo = m & df["title"].str.lower().str.contains(f["titulo"], regex=True, na=False)
    em_org = (m & df["orgs"].str.contains(f["org"], regex=True, na=False)) if f["org"] else em_titulo & False
    return df[em_titulo | em_org].assign(em_titulo=em_titulo, em_org=em_org).drop_duplicates("url")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--projeto")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--teste", action="store_true", help="so 2 dias, para conferir os titulos")
    ap.add_argument("--offline", action="store_true", help="refiltra data/raw/gkg_bruto.parquet sem consultar")
    a = ap.parse_args()
    bruto = RAW_DIR / "gkg_bruto.parquet"

    if a.offline:
        df = pd.read_parquet(bruto)
    else:
        cred = pydata_google_auth.get_user_credentials(["https://www.googleapis.com/auth/bigquery"])
        cli = bigquery.Client(project=a.projeto, credentials=cred)
        ini, fim = ("2025-02-10", "2025-02-11") if a.teste else (PERIODO_INICIO, PERIODO_FIM)
        # UMA consulta para todos os ativos: o custo e pelas colunas lidas, entao 5 consultas custariam 5x
        cfg = bigquery.QueryJobConfig(dry_run=a.dry_run, use_query_cache=False, query_parameters=[
            bigquery.ScalarQueryParameter("ini", "STRING", ini), bigquery.ScalarQueryParameter("fim", "STRING", fim)])
        job = cli.query(SQL.format(cond=SQL_LARGO), job_config=cfg)
        if a.dry_run:
            print(f"{ini} -> {fim}: a consulta vai ler {job.total_bytes_processed / 1e12:.3f} TB "
                  f"(sandbox gratuito: 1 TB/mes)")
            return
        df = job.to_dataframe()
        print(f"{len(df)} documentos | {job.total_bytes_processed / 1e12:.3f} TB lidos")
        df["title"] = df["title"].map(html.unescape, na_action="ignore")
        df["data"] = pd.to_datetime(df["dt"], format="%Y%m%d%H%M%S")
        df["seendate"] = df["data"].dt.strftime("%Y%m%dT%H%M%SZ")  # mesmo formato da DOC API: o resto nao muda
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        if not a.teste:
            df.to_parquet(bruto, index=False)  # salvo ANTES de filtrar: repetir a consulta custaria 0,42 TB

    timeline = []
    for ativo in FILTROS:
        sub = filtrar(df, ativo)
        print(f"{ativo:6s} {len(sub):8d} docs | {sub['em_titulo'].mean():.0%} com o termo no titulo | "
              f"{sub['title'].notna().mean():.0%} com titulo")
        if a.teste:
            print(sub[["seendate", "domain", "title"]].head(5).to_string(index=False))
            continue
        sub.drop(columns=["dt", "orgs"]).to_parquet(RAW_DIR / f"gkg_{ativo}.parquet", index=False)
        d = sub.groupby(sub["data"].dt.normalize()).agg(artigos=("url", "size"), tom=("tom", "mean"))
        timeline.append(d.rename_axis("data").reset_index().assign(ativo=ativo))
    if timeline:
        pd.concat(timeline)[["data", "ativo", "artigos", "tom"]].to_csv(RAW_DIR / "gdelt_timeline.csv", index=False)


if __name__ == "__main__":
    main()
