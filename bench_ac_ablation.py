# Experimento_AC_Ablation/bench_ac_ablation.py
#
# Benchmark de ablação AC — roda para TODOS os projetos de target_projects.json
#
#   Condição A — GA guiado por AT+AC (surrogate original)
#   Condição B — GA guiado por AT-only (surrogate ablacionado)
#
# Uso:
#   cd STFP/Experimento_AC_Ablation
#   python bench_ac_ablation.py
# -------------------------------------------------------------------

from __future__ import annotations
import sys, os, json, time, statistics
from pathlib import Path
from itertools import combinations

# -------------------------------------------------------------------
# sys.path
# -------------------------------------------------------------------
THIS_DIR  = Path(__file__).parent.resolve()
STFP_ROOT = THIS_DIR.parent
sys.path.insert(0, str(STFP_ROOT))
sys.path.insert(0, str(STFP_ROOT.parent))

# -------------------------------------------------------------------
# Importações do projeto
# -------------------------------------------------------------------
from Algorithms.GA.engine import run_ga_com_config
from Algorithms.Surrogate.team_fit_surrogate import TeamFitSurrogate
from team_fit_surrogate_at_only import TeamFitSurrogateATOnly
import Pipeline.evaluate_teams_sur as _eval_mod
from Pipeline.evaluate_teams_sur import avaliar_equipe_surrogate as _avaliar

# -------------------------------------------------------------------
# Carregar TODOS os projetos de target_projects.json
# -------------------------------------------------------------------
TARGET_JSON = THIS_DIR / "target_projects.json"
with open(TARGET_JSON, "r", encoding="utf-8") as f:
    _tdata = json.load(f)

ALL_PROJECTS = _tdata.get("projects", _tdata) if isinstance(_tdata, dict) else _tdata
print(f"[BENCH] {len(ALL_PROJECTS)} projetos carregados de {TARGET_JSON.name}")
for p in ALL_PROJECTS:
    print(f"  - {p['id']}: {p['name']}  (team_size={p.get('team_size', 4)})")

# -------------------------------------------------------------------
# Config do GA
# -------------------------------------------------------------------

GA_CONFIG = dict(
    pop_size       = 100,   # fine tuning
    geracoes       = 100,   # fine tuning
    stable_gens    = 10,    # fine tuning
    crossover_rate = 0.9,
    mutation_rate  = 0.05,
    crossover_operator = "ccc",
    report         = False,
    log_eval       = False,
    verbose        = False,
)

SEEDS = [42, 123, 777, 2024, 31415]

# -------------------------------------------------------------------
# Injeção do surrogate
# -------------------------------------------------------------------
def _set_surrogate(instance):
    _eval_mod._SUR_SINGLETON = instance

# -------------------------------------------------------------------
# Surrogate original (singleton lazy)
# -------------------------------------------------------------------
_surrogate_orig = None

def _get_surrogate_orig() -> TeamFitSurrogate:
    global _surrogate_orig
    if _surrogate_orig is None:
        params_path = (STFP_ROOT / "Calibration_surrogate" / "BN_Teacher"
                       / "results_teacher_bn" / "best_params_teacher_bn.json")
        if params_path.exists():
            _surrogate_orig = TeamFitSurrogate.from_params_file(params_path)
        else:
            _surrogate_orig = TeamFitSurrogate.from_default()
    return _surrogate_orig

# -------------------------------------------------------------------
# Avaliação post-hoc (sempre com AT+AC original)
# -------------------------------------------------------------------
def _avaliar_posthoc(team_ids: list, projeto_alvo: dict) -> dict:
    _set_surrogate(_get_surrogate_orig())
    try:
        res = _avaliar(team_ids, projeto_alvo, log=False)
        return {
            "AT_cont": res.get("AT_cont"),
            "AC_cont": res.get("AC_cont"),
            "AE_atac": res.get("media_AE"),
        }
    except Exception as e:
        print(f"[WARN] posthoc falhou: {e}")
        return {"AT_cont": None, "AC_cont": None, "AE_atac": None}

# -------------------------------------------------------------------
# Rodar uma condição para um projeto
# -------------------------------------------------------------------
def rodar_condicao(label: str, surrogate_instance, projeto_alvo: dict,
                   team_size: int, seeds: list) -> list[dict]:
    _set_surrogate(surrogate_instance)
    resultados = []
    for seed in seeds:
        cfg = dict(GA_CONFIG, seed=seed, team_size=team_size)
        t0  = time.perf_counter()
        res = run_ga_com_config(projeto_alvo, **cfg)
        dur = time.perf_counter() - t0

        best_team    = res["best_team"]
        best_fitness = res["best_fitness"]
        gens         = res["gens_executed"]
        stop         = res["stop_reason"]

        ph = _avaliar_posthoc(best_team, projeto_alvo)

        row = {
            "label":         label,
            "seed":          seed,
            "fitness_ga":    round(best_fitness, 6),
            "AE_atac_real":  round(ph["AE_atac"], 6) if ph["AE_atac"] is not None else None,
            "AT_cont":       round(ph["AT_cont"], 6) if ph["AT_cont"] is not None else None,
            "AC_cont":       round(ph["AC_cont"], 6) if ph["AC_cont"] is not None else None,
            "gens_executed": gens,
            "stop_reason":   stop,
            "best_team":     best_team,
            "duration_sec":  round(dur, 3),
        }
        print(
            f"    seed={seed:5d}  fit_ga={best_fitness:.4f}"
            f"  AE_real={ph['AE_atac'] or '?'!s:>7.4}  "
            f"AT={ph['AT_cont'] or '?'!s:>7.4}  AC={ph['AC_cont'] or '?'!s:>7.4}"
            f"  gens={gens:3d}  t={dur:.1f}s"
        )
        resultados.append(row)
    return resultados

# -------------------------------------------------------------------
# Stats helpers
# -------------------------------------------------------------------
def _stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"mean": None, "std": None, "min": None, "max": None}
    return {
        "mean": round(statistics.mean(vals), 6),
        "std":  round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0,
        "min":  round(min(vals), 6),
        "max":  round(max(vals), 6),
    }

def analisar(res_atac: list, res_at: list) -> dict:
    def col(rows, key): return [r[key] for r in rows]

    delta_ae   = [a["AE_atac_real"] - b["AE_atac_real"]
                  for a, b in zip(res_atac, res_at)
                  if a["AE_atac_real"] is not None and b["AE_atac_real"] is not None]
    delta_ac   = [a["AC_cont"] - b["AC_cont"]
                  for a, b in zip(res_atac, res_at)
                  if a["AC_cont"] is not None and b["AC_cont"] is not None]
    delta_at   = [a["AT_cont"] - b["AT_cont"]
                  for a, b in zip(res_atac, res_at)
                  if a["AT_cont"] is not None and b["AT_cont"] is not None]

    # Quantas seeds geraram equipes idênticas
    equipes_iguais = sum(
        1 for a, b in zip(res_atac, res_at)
        if sorted(a["best_team"]) == sorted(b["best_team"])
    )

    return {
        "AT+AC": {
            "AE_real":       _stats(col(res_atac, "AE_atac_real")),
            "AT_cont":       _stats(col(res_atac, "AT_cont")),
            "AC_cont":       _stats(col(res_atac, "AC_cont")),
            "gens_executed": _stats(col(res_atac, "gens_executed")),
        },
        "AT-only": {
            "AE_real":       _stats(col(res_at, "AE_atac_real")),
            "AT_cont":       _stats(col(res_at, "AT_cont")),
            "AC_cont":       _stats(col(res_at, "AC_cont")),
            "gens_executed": _stats(col(res_at, "gens_executed")),
        },
        "delta_pareado (AT+AC minus AT-only)": {
            "AE_real":  _stats(delta_ae),
            "AC_cont":  _stats(delta_ac),
            "AT_cont":  _stats(delta_at),
        },
        "equipes_iguais": {
            "n": equipes_iguais,
            "total": len(res_atac),
            "pct": round(100 * equipes_iguais / len(res_atac), 1),
        },
    }

# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    output_dir = THIS_DIR / "results"
    output_dir.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")

    todos_raw     = {}
    todos_summary = {}

    sur_orig  = _get_surrogate_orig()
    sur_atonly = TeamFitSurrogateATOnly.from_default()

    for proj in ALL_PROJECTS:
        pid       = proj["id"]
        pname     = proj["name"]
        team_size = proj.get("team_size", 4)
        projeto_alvo = {
            "dominio":     proj["dominio"],
            "ecossistema": proj["ecossistema"],
            "linguagens":  proj["linguagens"],
        }

        print(f"\n{'='*60}")
        print(f"  PROJETO {pid}: {pname}  (team_size={team_size})")
        print(f"{'='*60}")

        print(f"\n  >> Condição AT+AC")
        res_atac = rodar_condicao("AT+AC", sur_orig,  projeto_alvo, team_size, SEEDS)

        print(f"\n  >> Condição AT-only")
        res_at   = rodar_condicao("AT-only", sur_atonly, projeto_alvo, team_size, SEEDS)

        analise = analisar(res_atac, res_at)

        todos_raw[pid]     = {"AT+AC": res_atac, "AT-only": res_at}
        todos_summary[pid] = {"projeto": pname, "analise": analise}

        # Mini-resumo por projeto
        eq = analise["equipes_iguais"]
        d  = analise["delta_pareado (AT+AC minus AT-only)"]
        dae = (d["AE_real"] or {}).get("mean", 0) or 0
        dac = (d["AC_cont"] or {}).get("mean", 0) or 0
        print(f"\n  [{pid}] equipes iguais: {eq['n']}/{eq['total']} ({eq['pct']}%)"
              f"  Δ AE={dae:+.4f}  Δ AC={dac:+.4f}")

    # Salvar tudo
    raw_path     = output_dir / f"after_fine_tuning_ablation_all_raw_{ts}.json"
    summary_path = output_dir / f"after_fine_tuning_ablation_all_summary_{ts}.json"

    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(todos_raw, f, ensure_ascii=False, indent=2)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(todos_summary, f, ensure_ascii=False, indent=2)

    # Tabela final consolidada
    print(f"\n{'='*60}")
    print("  TABELA CONSOLIDADA — TODOS OS PROJETOS")
    print(f"{'='*60}")
    print(f"  {'Proj':<6} {'Iguais':>8} {'AE AT+AC':>10} {'AE AT-only':>12} {'Δ AE':>8} {'Δ AC':>8}")
    print(f"  {'-'*6} {'-'*8} {'-'*10} {'-'*12} {'-'*8} {'-'*8}")

    delta_aes_global = []
    delta_acs_global = []

    for pid, s in todos_summary.items():
        a    = s["analise"]
        eq   = a["equipes_iguais"]
        d    = a["delta_pareado (AT+AC minus AT-only)"]
        atac = a["AT+AC"]["AE_real"]["mean"] or 0
        ato  = a["AT-only"]["AE_real"]["mean"] or 0
        dae  = (d["AE_real"] or {}).get("mean") or 0
        dac  = (d["AC_cont"] or {}).get("mean") or 0
        delta_aes_global.append(dae)
        delta_acs_global.append(dac)
        print(f"  {pid:<6} {eq['n']}/{eq['total']} ({eq['pct']:>4}%)  "
              f"{atac:>10.4f}  {ato:>12.4f}  {dae:>+8.4f}  {dac:>+8.4f}")

    # Média global
    mae = statistics.mean(delta_aes_global)
    mac = statistics.mean(delta_acs_global)
    print(f"\n  {'MÉDIA':<6} {'':>8} {'':>10} {'':>12}  {mae:>+8.4f}  {mac:>+8.4f}")

    print(f"\n  CONCLUSÃO GERAL:")
    if abs(mae) < 0.01:
        print("  → Δ AE médio negligenciável. Cortar AC é seguro.")
    elif mae > 0:
        print(f"  → AT+AC supera AT-only em média por {mae:.4f} de AE.")
        print("    AC está contribuindo — remover vai subestimar qualidade das equipes.")
    else:
        print(f"  → AT-only supera AT+AC em média. Resultado inesperado — verificar.")

    print(f"\n[OK] Raw     → {raw_path}")
    print(f"[OK] Summary → {summary_path}")


if __name__ == "__main__":
    main()
