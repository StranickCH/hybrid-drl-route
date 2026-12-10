"""
table9_30.py -- Table 9 (Section 5.10) from the 30-episode CSVs, one convention for both protocols.

Inputs (results/section510/): per_episode_A_30.csv, per_episode_B_30.csv, static_B_30.csv
Output: table9_30.md (printed and written next to the inputs)

Conventions
  - unit of independence = training seed (10); each seed value = mean over departures x 30 episodes
  - references are paired: the reference for seed s is averaged over the same departures and starts
  - gap = median seed / reference mean - 1 (as in Sections 5.5-5.9); Wilcoxon signed-rank on the
    10 paired seed differences (agent seed mean - paired reference seed mean)
  - 95 % CI = percentile bootstrap of the seed mean (10,000 resamples, rng seed 0)
  - stress-20 = the 20 June departures with the highest Dijkstra-PLANNED cost (from protocol A),
    the same set in both protocols
  - within-voyage: per-departure means over seeds x episodes, NET = time-varying - static, paired

Run (from the repository folder):  python table9_30.py results/section510
"""
import sys
import csv
from pathlib import Path
import numpy as np
from scipy import stats

D = Path(sys.argv[1] if len(sys.argv) > 1 else "results/section510")
SEEDS = range(10)


def load(name):
    return list(csv.DictReader(open(D / name, encoding="utf-8")))


A, B, S = load("per_episode_A_30.csv"), load("per_episode_B_30.csv"), load("static_B_30.csv")
planned = {r["t_dep"]: float(r["planned"]) for r in A}
STRESS = set(sorted(planned, key=planned.get)[-20:])
assert len(planned) == 120 and {r["t_dep"] for r in B} == set(planned), "departure sets differ"


def boot_ci(a, n=10000):
    rng = np.random.default_rng(0)
    m = rng.choice(a, (n, len(a)), replace=True).mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def iqm(a):
    q = np.sort(a); k = len(q) // 4
    return q[k:len(q) - k].mean()


def wil(d):
    return stats.wilcoxon(d).pvalue if np.ptp(d) > 0 else float("nan")


def seed_means(rows, key, tag, sel):
    return np.array([np.mean([float(r[key]) for r in rows
                              if r["agent"] == tag and int(r["seed"]) == s and (sel is None or r["t_dep"] in sel)])
                     for s in SEEDS])


def block(rows, refs, title):
    out = [f"### {title}", ""]
    for scope, sel in (("full", None), ("stress-20", STRESS)):
        ref_s = {k: seed_means(rows, k, "dist", sel) for k in refs}      # refs are agent-independent
        ref_m = {k: v.mean() for k, v in ref_s.items()}
        out.append(f"**{scope}** -- " + ", ".join(f"{k} {ref_m[k]:.3f}" for k in refs))
        out.append("")
        out.append("| Method | Mean | 95 % CI | SD | Median | IQM | Arr. % | "
                   + " | ".join(f"vs {k} (p)" for k in refs) + " |")
        out.append("|---" * (7 + len(refs)) + "|")
        sm = {}
        for tag in ("dist", "static"):
            x = seed_means(rows, "cost", tag, sel); sm[tag] = x
            arr = 100 * np.mean([float(r["arrived"]) for r in rows
                                 if r["agent"] == tag and (sel is None or r["t_dep"] in sel)])
            lo, hi = boot_ci(x)
            gaps = " | ".join(f"{100*(np.median(x)/ref_m[k]-1):+.1f} % ({wil(x-ref_s[k]):.3f})" for k in refs)
            out.append(f"| PPO-{tag} | {x.mean():.2f} | {lo:.2f}-{hi:.2f} | {x.std(ddof=1):.2f} | "
                       f"{np.median(x):.2f} | {iqm(x):.2f} | {arr:.1f} | {gaps} |")
        mw = stats.mannwhitneyu(sm["static"], sm["dist"]).pvalue
        out += ["", f"Mann-Whitney PPO-static vs PPO-dist: p = {mw:.4f}", ""]
    return out


out = ["# Table 9 -- Section 5.10, 30 episodes per seed and departure (paired references)", "",
       f"stress-20 = 20 most expensive departures by planned cost; set used in both protocols", ""]
out += block(A, ("planned", "executed"), "Protocol A -- unseen map, frozen at departure")
out += block(B, ("frozen", "replan"), "Protocol B -- map updated every hour")

# within-voyage
tvc = {}
for r in B:
    tvc.setdefault((r["t_dep"], int(r["seed"])), (float(r["frozen"]), float(r["replan"])))
stc = {(r["t_dep"], int(r["seed"])): (float(r["frozen_static"]), float(r["replan_static"])) for r in S}
deps = sorted(planned)
dm = lambda src, i: np.array([np.mean([src[(d, s)][i] for s in SEEDS]) for d in deps])
ftv, rtv, fst, rst = dm(tvc, 0), dm(tvc, 1), dm(stc, 0), dm(stc, 1)
lines = []
for name, rel in (("time-varying (replan - frozen)", 100 * (rtv - ftv) / ftv),
                  ("static churn (replan - frozen)", 100 * (rst - fst) / fst),
                  ("NET (time-varying - static)", 100 * (rtv - ftv) / ftv - 100 * (rst - fst) / fst)):
    lo, hi = boot_ci(rel)
    lines.append(f"- {name}: mean {rel.mean():+.2f} % [{lo:+.2f}, {hi:+.2f}]  median {np.median(rel):+.2f} %  "
                 f"Wilcoxon(n=120) p = {wil(rel):.2e}")
out += ["### Within-voyage, 120 departures", ""] + lines + [""]

# stress-20 set check vs frozen-based selection used in summary_B_30.md
fz = {}
for r in B:
    fz.setdefault(r["t_dep"], float(r["frozen"]))
st_frozen = set(sorted(fz, key=fz.get)[-20:])
out.append(f"[check] stress-20 by planned vs by frozen(seed 0): {len(STRESS & st_frozen)}/20 departures in common")

txt = "\n".join(out)
(D / "table9_30.md").write_text(txt, encoding="utf-8")
print(txt)
