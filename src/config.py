from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = DATA_DIR / "results"
GRAFICOS_DIR = ROOT_DIR / "graficos"

# ---------------------------------------------------------------------------
# CONSULTAS GDELT
#
# Achados da sonda de viabilidade (19/08/2026) — ver GUIA §14:
#
#  1. O GDELT NAO NORMALIZA ACENTOS. Testado no dia 2025-02-11:
#         "Itau Unibanco" sourcelang:portuguese  ->   0 artigos
#         Itau sourcelang:portuguese             ->   1 artigo
#         Itau COM ACENTO (Itaú)                 ->  18 artigos, 17 dominios
#     Sempre grafar com acento. Nunca "normalizar" o termo antes de consultar.
#
#  2. FRASE EXATA entre aspas e restritiva demais. Preferir OR de termos.
#
#  3. Volume observado (dia util): PETR4 ~20/dia, ITUB4 ~18/dia, BTC ~181/dia.
#     Acima do MIN_NOTICIAS_DIA para as acoes; folgado para cripto.
#
#  4. VALE3 AINDA NAO RESOLVIDO: "Vale" sozinho devolveu 1 artigo, o que e
#     anomalo. E palavra comum em portugues ("vale a pena", "vale-refeicao"),
#     entao o problema pode ser de tokenizacao ou de o termo ser generico
#     demais. RESOLVER ANTES DA COLETA — e o risco R1 do plano.
# ---------------------------------------------------------------------------

ATIVOS_ACOES = {
    "PETR4": {
        "ticker": "PETR4.SA",
        "query_gdelt": "(Petrobras OR PETR4) sourcelang:portuguese",
        "tipo": "acao",
    },
    "VALE3": {
        "ticker": "VALE3.SA",
        # PROVISORIO — validar antes de coletar (ver nota 4 acima)
        "query_gdelt": '("Vale S.A." OR VALE3 OR "minério de ferro") sourcelang:portuguese',
        "tipo": "acao",
    },
    "ITUB4": {
        "ticker": "ITUB4.SA",
        # ACENTO OBRIGATORIO em "Itaú" — sem ele a consulta devolve ~0
        "query_gdelt": "(Itaú OR ITUB4) sourcelang:portuguese",
        "tipo": "acao",
    },
}

ATIVOS_CRIPTO = {
    "BTC": {
        "ticker": "BTC-USD",
        "query_gdelt": "(Bitcoin OR BTC) sourcelang:english",
        "tipo": "cripto",
    },
    "ETH": {
        "ticker": "ETH-USD",
        # "ETH" sozinho e ambiguo demais (ETH Zurich, etc.) — nao usar isolado
        # parenteses so sao aceitos em volta de OR — "(Ethereum)" e recusado pela API
        "query_gdelt": "Ethereum sourcelang:english",
        "tipo": "cripto",
    },
}

TODOS_ATIVOS = {**ATIVOS_ACOES, **ATIVOS_CRIPTO}

PERIODO_INICIO = "2022-01-01"
PERIODO_FIM = "2026-08-31"

MODELO_SENTIMENTO_PT = "lucas-leme/FinBERT-PT-BR"
MODELO_SENTIMENTO_EN = "ProsusAI/finbert"

# ATENCAO — a ordem dos rotulos NAO e a convencional. Verificado nos config.json:
#     lucas-leme/FinBERT-PT-BR  ->  0=POSITIVE, 1=NEGATIVE, 2=NEUTRAL
#     ProsusAI/finbert          ->  0=positive, 1=negative, 2=neutral
#     burakutf/finetuned-finbert-crypto -> 0=negative, 1=neutral, 2=positive  (!)
# A convencao que a maioria dos tutoriais assume e 0=neg,1=neu,2=pos.
# NUNCA indexar por posicao: ler model.config.id2label ou usar pipeline().
# Indexar errado inverte o indice de sentimento inteiro SEM gerar erro.

SEED = 42

# --- coleta ---
TICKER_MERCADO = "^BVSP"        # indispensavel para o market model (estudo de eventos)
GDELT_MAX_RECORDS = 250         # teto por consulta; se bater, refatiar em janelas de 6h
GDELT_ESPERA_S = 10             # o rate limit e agressivo e CUMULATIVO — nao baixar disso

# --- alinhamento temporal ---
TZ_MERCADO = "America/Sao_Paulo"
HORA_CORTE_B3 = "17:00"         # noticia apos o fechamento vai para o proximo pregao

# --- indice de sentimento ---
MIN_NOTICIAS_DIA = 3            # abaixo disso o indice e NaN, nunca zero

# --- analise estatistica ---
DEFASAGENS_GRANGER = range(1, 6)
LAGS_CCF_MAX = 10
JANELA_EVENTOS = (-5, 5)
JANELA_ESTIMACAO = 120          # pregoes para estimar alfa/beta do market model
PERCENTIL_EXTREMO = (10, 90)
N_PERMUTACOES = 1000            # placebos
ALPHA_FDR = 0.05
