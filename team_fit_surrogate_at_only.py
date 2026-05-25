# Experimento_AC_Ablation/team_fit_surrogate_at_only.py
#
# Surrogate AT-only: versão ablacionada que REMOVE o AC do cálculo de AE.
# Usado no benchmark bench_ac_ablation.py para medir o efeito de cortar AC.
#
# Diferença em relação a team_fit_surrogate.py:
#   AE_sur = AT_sur  (direto, sem MIXMINMAX com AC)
#
# A interface pública (evaluate → dict) é idêntica à TeamFitSurrogate
# original para que o bench possa chamar os dois de forma intercambiável.
# -------------------------------------------------------------------

from __future__ import annotations
import math
from typing import List, Dict, Any, Optional

# -------------------------------------------------------------------
# Centróides ordinais (VL L M H VH)
# -------------------------------------------------------------------
CENTROIDES: List[float] = [0.1, 0.3, 0.5, 0.7, 0.9]

W_DOM_DEFAULT  = 3
W_ECO_DEFAULT  = 1
W_LING_DEFAULT = 5


def _at_surrogate(Dom: float, Eco: float, Ling: Optional[float],
                  w_dom: int = W_DOM_DEFAULT,
                  w_eco: int = W_ECO_DEFAULT,
                  w_ling: int = W_LING_DEFAULT,
                  missing_ling: float = 0.5) -> float:
    """WMEAN(Dom, Eco, Ling) — idêntico ao original."""
    L_eff = missing_ling if Ling is None else float(Ling)
    return (w_dom * float(Dom) + w_eco * float(Eco) + w_ling * L_eff) / (w_dom + w_eco + w_ling)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _ae_to_dist(ae_mean: float, sigma: float) -> List[float]:
    """Gaussiana truncada → 5 estados. Idêntica ao original."""
    if sigma is None or sigma <= 1e-9:
        k = min(range(5), key=lambda i: abs(CENTROIDES[i] - ae_mean))
        dist = [0.0] * 5
        dist[k] = 1.0
        return dist
    bins = [-1e9, 0.2, 0.4, 0.6, 0.8, 1e9]
    ps = []
    for i in range(5):
        lo, hi = bins[i], bins[i + 1]
        p = (_norm_cdf((hi - ae_mean) / sigma)
             - _norm_cdf((lo - ae_mean) / sigma))
        ps.append(max(0.0, p))
    s = sum(ps)
    return [p / s for p in ps] if s > 0 else [0.2] * 5


class TeamFitSurrogateATOnly:
    """
    Surrogate AT-only (sem AC).

    AE_sur = AT_sur — o fitness do GA é determinado exclusivamente
    pela adequação técnica da equipe ao projeto (domínio, ecossistema,
    linguagens). A compatibilidade entre pares (AC) é ignorada.

    Interface idêntica a TeamFitSurrogate.evaluate() para facilitar
    a comparação direta no bench.
    """

    def __init__(self,
                 w_dom:  int   = W_DOM_DEFAULT,
                 w_eco:  int   = W_ECO_DEFAULT,
                 w_ling: int   = W_LING_DEFAULT,
                 sigma_ae: float = 0.15,
                 missing_ling: float = 0.5):
        self.w_dom        = w_dom
        self.w_eco        = w_eco
        self.w_ling       = w_ling
        self.sigma_ae     = sigma_ae
        self.missing_ling = missing_ling

    @classmethod
    def from_default(cls) -> "TeamFitSurrogateATOnly":
        return cls()

    def evaluate(self,
                 Dom: float,
                 Eco: float,
                 Ling: Optional[float],
                 ac_dist: List[float]) -> Dict[str, Any]:
        """
        Avalia uma equipe ignorando ac_dist.

        Retorna dict com as mesmas chaves do TeamFitSurrogate.evaluate()
        para compatibilidade com evaluate_teams.py e engine.py.
        AC_cont é retornado como None para sinalizar que foi omitido.
        """
        AT = _at_surrogate(Dom, Eco, Ling,
                           self.w_dom, self.w_eco, self.w_ling,
                           self.missing_ling)
        AE = AT
        dist = _ae_to_dist(AE, self.sigma_ae)

        return {
            "AT_sur":       AT,
            "AC_cont":      None,
            "AE_sur":       AE,
            "dist_AE":      dist,
            "media_AE":     AE,
            "distribuicao": dist,
            "AT_cont":      AT,
        }

    def __repr__(self):
        return (f"TeamFitSurrogateATOnly("
                f"w_dom={self.w_dom}, w_eco={self.w_eco}, w_ling={self.w_ling}, "
                f"sigma_ae={self.sigma_ae})")
