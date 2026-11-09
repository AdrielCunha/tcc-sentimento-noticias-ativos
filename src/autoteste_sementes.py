"""Autoteste repetido em varias sementes: com noticia aleatoria, quantas vezes cada teste da "significativo"?

Uma rodada so (analise_series.py --autoteste) mostra um resultado; a taxa de falso positivo precisa de
varias. Com alfa = 5%, um teste bem calibrado da p < 0,05 em ~5% das sementes.

    python src/autoteste_sementes.py [N]      # sementes 1..N (padrao 20); pula as que ja rodaram

Saida: data/results/autoteste/sementes_resumo.csv (uma linha por semente) e o resumo das taxas na tela.
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd

from config import ALPHA_FDR, RESULTS_DIR

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
BASE = RESULTS_DIR / "autoteste"
script = Path(__file__).with_name("analise_series.py")

linhas = []
for k in range(1, N + 1):
    pasta = BASE / f"semente_{k}"
    if not (pasta / "har_rv.csv").exists():
        print(f"semente {k}...", flush=True)
        subprocess.run([sys.executable, str(script), "--autoteste", f"--semente={k}"], check=True,
                       stdout=subprocess.DEVNULL)
    g = pd.read_csv(pasta / "granger.csv")
    har = pd.read_csv(pasta / "har_rv.csv")
    c = pd.read_csv(pasta / "ccf.csv")
    cruz = pd.read_csv(pasta / "placebo_cruzado.csv")
    prim, expl = g[g["primaria"]], g[~g["primaria"]]
    fora = (c["ccf"].abs() > c["banda"]) & (c["lag"] != 0)
    por_ativo = har.groupby("ativo")["p_placebo_dR2"].first()
    linhas.append({"semente": k,
                   "primaria_p_min": prim["p"].min(), "primaria_n_sig": int((prim["p"] < 0.05).sum()),
                   "primaria_n_testes": len(prim),
                   "fdr_n_descobertas": int((expl["q_FDR"] < ALPHA_FDR).sum()),
                   "ccf_fora": int(fora.sum()), "ccf_testadas": int((c["lag"] != 0).sum()),
                   "har_HAC_n_sig": int((har["p_HAC"] < 0.05).sum()), "har_HAC_n_testes": len(har),
                   "har_placebo_n_sig": int((por_ativo < 0.05).sum()), "har_placebo_n_testes": len(por_ativo),
                   "cruzado_n_sig": int((cruz["p"] < 0.05).sum()), "cruzado_n_testes": len(cruz)})

r = pd.DataFrame(linhas)
r.to_csv(BASE / "sementes_resumo.csv", index=False)
taxa = lambda a, b: r[a].sum() / r[b].sum()
print(f"\n{len(r)} sementes. Taxa de p < 0,05 (esperado ~5% se calibrado):")
print(f"  primaria (Granger lag 1)  {taxa('primaria_n_sig', 'primaria_n_testes'):.1%}")
print(f"  HAR, p-valor HAC          {taxa('har_HAC_n_sig', 'har_HAC_n_testes'):.1%}")
print(f"  HAR, p-valor por placebo  {taxa('har_placebo_n_sig', 'har_placebo_n_testes'):.1%}")
print(f"  placebo cruzado           {taxa('cruzado_n_sig', 'cruzado_n_testes'):.1%}")
print(f"  CCF fora da banda         {taxa('ccf_fora', 'ccf_testadas'):.1%}")
print(f"Sementes com alguma descoberta no FDR (q < {ALPHA_FDR}): {(r['fdr_n_descobertas'] > 0).mean():.0%}")
