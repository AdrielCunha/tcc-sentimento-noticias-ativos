"""Funcoes estatisticas compartilhadas por analise_series.py e volume_volatilidade.py."""
import numpy as np
from statsmodels.tsa.ar_model import ar_select_order


def granger_F(y, x, p):
    """F de Granger x -> y com p lags, por MQO direto (rapido o bastante para 1000 placebos)."""
    n = len(y)
    Y = y[p:]
    lag = lambda s: np.column_stack([s[p - k:n - k] for k in range(1, p + 1)])
    R = np.column_stack([np.ones(n - p), lag(y)])
    U = np.column_stack([R, lag(x)])
    rss_r = np.sum((Y - R @ np.linalg.lstsq(R, Y, rcond=None)[0]) ** 2)
    rss_u = np.sum((Y - U @ np.linalg.lstsq(U, Y, rcond=None)[0]) ** 2)
    return ((rss_r - rss_u) / p) / (rss_u / (n - p - U.shape[1]))


def prebranquear(x, y):
    """Box-Jenkins: AR(p) ajustado em x; o MESMO filtro aplicado em y."""
    sel = ar_select_order(x, maxlag=10, ic="aic", trend="c")
    lags = sel.ar_lags or []
    fit = sel.model.fit()
    phi = np.zeros(max(lags, default=0) + 1)
    for l, c in zip(lags, fit.params[1:]):
        phi[l] = c
    filtro = lambda s: s[len(phi) - 1:] - sum(phi[k] * s[len(phi) - 1 - k:len(s) - k] for k in range(1, len(phi)))
    return filtro(x), filtro(y), len(lags)


def ccf(a, b, kmax):
    """corr(a_t, b_{t+k}) para k = -kmax..kmax. k > 0: a ANTECEDE b."""
    a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    n = len(a)
    return {k: np.mean(a[max(0, -k):n - max(0, k)] * b[max(0, k):n - max(0, -k)]) for k in range(-kmax, kmax + 1)}
