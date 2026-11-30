# Sentimento de notícias financeiras e preços de ativos (TCC2)

![Python](https://img.shields.io/badge/python-3-3776AB?logo=python&logoColor=white)
![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green)
![Dados](https://img.shields.io/badge/dados-GDELT%20%7C%20CVM%20%7C%20Yahoo-lightgrey)

O sentimento das manchetes antecede o preço, ou só vem depois dele? Este repositório mede o sentimento de
422 mil manchetes do GDELT com FinBERT e o compara com os preços de PETR4, VALE3, ITUB4, Bitcoin e Ethereum,
com testes desenhados para não confundir coincidência com relação.

![Preço e sentimento em torno de dois eventos](graficos/casos.png)

*Preço (em cima, início da janela = 100) e sentimento diário $S^{prob}$ (embaixo) dez dias antes e depois da
quebra da FTX e da troca do presidente da Petrobras. Nos dois casos, o sentimento muda junto com o preço ou
depois dele.*

Implementação do TCC de Adriel dos Santos Cunha (Engenharia de Computação, UNIFEI, *campus* Itabira),
orientado pelo Prof. Walter Aoiama Nagai.

O estudo é **inferencial**, não preditivo. Ele testa se o sentimento das manchetes (FinBERT) está associado
ao comportamento dos preços de cinco ativos e se essa associação sobrevive a salvaguardas explícitas contra
correlação espúria. Os ativos são PETR4, VALE3, ITUB4, BTC e ETH, de 01/2022 a 08/2026.

## Resultado principal

O sentimento das notícias acompanha o mercado, mas não o antecede.

- A hipótese primária, sentimento precedendo o retorno na defasagem 1 (Granger), é nula em PETR4, BTC e ETH.
- A direção inversa é forte: o retorno de ontem explica o sentimento de hoje.
- Nos dias de sentimento extremo das criptomoedas, o preço já tinha andado nos 5 dias anteriores e não anda
  nos 4 dias seguintes. Esse resultado sobrevive à correção para múltiplos testes.

Os números estão em `data/results/` e são todos gerados pelos scripts abaixo.

## Como rodar

```bash
pip install -r requirements.txt
python rodar_tudo.py
```

Sem argumentos, o `rodar_tudo.py` refaz todas as análises a partir de `data/processed/`, que já vem no
repositório com o sentimento de cada manchete calculado. Leva alguns minutos e não precisa de GPU nem de
conta no Google Cloud.

Para refazer as etapas caras:

| Comando | O que acrescenta | Custo |
|---|---|---|
| `python rodar_tudo.py --sentimento` | FinBERT sobre as manchetes | ~3 h em CPU; exige `data/raw/gkg_*.parquet` |
| `python rodar_tudo.py --coletar --projeto ID` | coleta de preços, CVM e GDELT | ~0,42 TB lidos no BigQuery (a cota gratuita é de 1 TB/mês) |

Os `gkg_*.parquet` não estão no repositório porque o bruto tem 107 MB, acima do limite do GitHub. A coleta os
recria. Para estimar o custo antes de rodar: `python src/coletar_bigquery.py --projeto ID --dry-run`.

## Pipeline

| Ordem | Script | Faz | Saída |
|---|---|---|---|
| 1 | `coletar_precos.py` | preços ajustados (yfinance), 5 ativos + IBOV | `data/raw/precos.csv` |
| 2 | `coletar_cvm.py` | fatos relevantes das 3 empresas (dados abertos da CVM) | `data/raw/cvm_fatos_relevantes.csv` |
| 3 | `coletar_bigquery.py` | manchetes do GDELT GKG 2.1 via BigQuery, filtradas por ativo | `data/raw/gkg_*.parquet`, `gdelt_timeline.csv` |
| 4 | `sentimento.py` | FinBERT-PT-BR (ações) e FinBERT (cripto) em cada manchete | `data/processed/sentimento_*.parquet` |
| 5 | `indice.py` | alinhamento ao pregão (corte das 17h) e índices diários | `data/processed/painel_*.csv` |
| 6 | `analise_series.py` | ADF/KPSS, CCF pré-branqueada, Granger + FDR, placebos, HAR-RV | `data/results/*.csv` |
| 6b | `analise_series.py --autoteste` | o mesmo, com notícias aleatórias: tudo deve dar nulo | `data/results/autoteste/` |
| 7 | `estudo_eventos.py` | estudo de eventos (CVM e sentimento extremo), BMP + Corrado + FDR | `data/results/eventos_*.csv` |
| 8 | `volume_volatilidade.py` | volume de notícias em dias de movimento brusco, defasagem | `data/results/volume_*.csv` |
| 9 | `descritivas.py` | números descritivos citados no artigo | `data/results/descritivas_*.csv` |
| 10 | `maiores_movimentos.py` | 20 maiores altas e quedas de cada ativo × sentimento antes e depois; manchete mais repetida | `data/results/maiores_movimentos*` |
| 11 | `figuras.py` | figuras do artigo (CCF, placebo, maiores movimentos) | `graficos/*.pdf` |
| — | `robustez.py` | retorno → sentimento com mais defasagens, HAC e placebo; índice com corte às 16h/18h e sem manchetes de fechamento; índice só com o ativo no título; HAR com sentimento com sinal; séries sem tendência | `data/results/robustez_*.csv` |
| — | `vazamento_ccf.py` | CCF em +1 nas criptos: pré-branqueamento de Haugh, filtro AR(1) e simulação | `data/results/vazamento_ccf.csv` |
| — | `cvm_assuntos.py` | tipos de fato relevante por palavras-chave do assunto | `data/results/cvm_assuntos*.csv` |
| — | `poder.py` | poder da hipótese primária: efeito conhecido injetado no retorno real, efeito mínimo detectável | `data/results/poder_*.csv` |
| — | `episodios.py` | busca exploratória: maiores altas e quedas acumuladas em 5 pregões e choques simultâneos em vários ativos | `data/results/episodios.csv`, `choques_comuns.csv` |
| — | `autoteste_sementes.py` | autoteste em 50 sementes: taxa de falso positivo de cada teste | `data/results/autoteste/sementes_resumo.csv` |
| — | `medir_texto_completo.py` | URLs que ainda abrem, tamanho do texto completo, custo de 512 tokens | `data/results/texto_completo_*.csv` |
| — | `validacao.py` | amostra e avalia a anotação humana (kappa, alfa de Krippendorff) | `data/results/anotacao/` |

Os três últimos não estão no `rodar_tudo.py`: `autoteste_sementes.py` leva ~1 h e `medir_texto_completo.py`
acessa uma amostra de 1.000 páginas de notícia, cujo resultado muda com o tempo.

Apoio: `config.py` (parâmetros), `estatistica.py` (Granger F, pré-branqueamento, CCF).

Os scripts `gdelt.py`, `coletar_timeline_gdelt.py` e `coletar_manchetes.py` são da rota antiga, pela DOC 2.0
API do GDELT. Ela foi abandonada porque devolve no máximo 250 artigos por consulta e passou a recusar
requisições por limitação de taxa. Esses scripts não fazem parte do pipeline final.

## Decisões de método

- **Modelos.** `lucas-leme/FinBERT-PT-BR` classifica as manchetes em português (ações) e `ProsusAI/finbert`
  as em inglês (cripto). Cada manchete passa por um único modelo, o do seu idioma. Nos dois modelos a ordem
  dos rótulos é 0 = positivo, 1 = negativo, 2 = neutro, e o PT-BR vem configurado como multirrótulo. Por
  isso o `softmax` é forçado e a soma das probabilidades é verificada.
- **Índice.** `S_prob` é a média de `p_pos − p_neg` no dia. Com menos de 3 manchetes, o índice do dia é
  ausente, não zero.
- **Exclusões.** VALE3 e ITUB4 têm cobertura esparsa (69% e 43% dos pregões sem índice). Pela regra fixada
  antes da análise (lacuna > 20%), ficam fora das séries temporais e entram só no estudo de eventos.
- **Salvaguardas.** Hipótese primária declarada antes de rodar. FDR (Benjamini-Hochberg) sobre todo o resto.
  Placebos por deslocamento circular (1.000 réplicas). Placebo cruzado entre classes de ativo (nunca
  BTC↔ETH, que têm correlação de 0,85). Autoteste com notícias aleatórias.

## Validação humana

`data/results/anotacao/` traz a amostra de 700 manchetes (`gabarito.csv`, com a previsão do modelo) e as
planilhas dos anotadores, que fizeram a anotação às cegas. `python src/validacao.py avaliar` recalcula
acurácia, kappa, alfa de Krippendorff e os intervalos por *bootstrap*.

## Estrutura

```
src/              scripts do pipeline (um por etapa)
data/raw/         preços, fatos relevantes da CVM e linha do tempo do GDELT
data/processed/   sentimento de cada manchete e painéis diários por ativo
data/results/     tabelas e logs de cada análise
graficos/         figuras do artigo
rodar_tudo.py     refaz todas as análises
```

## Dados e licença

O código está sob a licença MIT (`LICENSE`). Os dados vêm de fontes públicas e seguem os termos delas:
GDELT (uso livre com citação), dados abertos da CVM e preços do Yahoo Finance via `yfinance`. As manchetes
pertencem aos seus veículos; o repositório guarda só o título, o endereço e as medidas calculadas.

## Como citar

> CUNHA, Adriel dos Santos. *Análise do impacto do sentimento de notícias financeiras em ativos do mercado
> de ações brasileiro e do mercado de criptomoedas.* Trabalho de Conclusão de Curso (Engenharia de
> Computação), Universidade Federal de Itajubá, *campus* Itabira, 2026. Orientador: Walter Aoiama Nagai.
