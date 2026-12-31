"""جمع‌بندی: هر نسخه، کل و هر ارز و سه دورهٔ زمانی (۶۰/۲۰/۲۰)، به‌همراه پایهٔ تصادفی و پرتفوی ۱٪ ریسک."""
import glob, json, numpy as np, pandas as pd
R = pd.concat([pd.read_csv(f) for f in glob.glob("all/**/ichicross_*.csv", recursive=True)])
B = pd.concat([pd.read_csv(f) for f in glob.glob("all/**/rand_*.csv", recursive=True)])
t0, t1 = R.entry_t.min(), R.entry_t.max(); a, b = t0 + .6 * (t1 - t0), t0 + .8 * (t1 - t0)
R["period"] = np.where(R.entry_t < a, "dev", np.where(R.entry_t < b, "val", "test"))
def st(x):
    if not len(x): return {}
    w = x.R_net[x.R_net > 0].sum(); l = -x.R_net[x.R_net < 0].sum()
    return dict(n=int(len(x)), win=round(float(x.win.mean()), 3), avgR_gross=round(float(x.R_gross.mean()), 3),
                avgR_net=round(float(x.R_net.mean()), 3), sumR_net=round(float(x.R_net.sum()), 1),
                PF=round(float(w / l), 2) if l > 0 else None, med_stop_pct=round(float(x.stop_pct.median() * 100), 3),
                cost_R=round(float(x.cost_R.mean()), 3))
out = {"random_baseline": dict(n=int(len(B)), avgR_net=round(float(B.R_net.mean()), 3))}
rows = []
for v, g in R.groupby("variant"):
    e = g.sort_values("exit_t"); eq = 10000.0; peak = eq; mdd = 0
    for r in e.R_net: eq *= 1 + .01 * r; peak = max(peak, eq); mdd = max(mdd, 1 - eq / peak)
    out[v] = dict(all=st(g), by_period={p: st(g[g.period == p]) for p in ("dev", "val", "test")},
                  by_symbol={s: st(x) for s, x in g.groupby("symbol")}, by_cross={k: st(x) for k, x in g.groupby("cross")},
                  stop_lt_0_3pct=st(g[g.stop_pct < .003]), stop_ge_0_3pct=st(g[g.stop_pct >= .003]),
                  portfolio_1pct=dict(final=round(eq), maxDD_pct=round(mdd * 100, 1)))
    s = out[v]["all"]; rows.append(f"| {v} | {s['n']} | {s['win']:.1%} | {s['avgR_gross']:+.3f} | {s['avgR_net']:+.3f} | {s['PF']} | " +
        " | ".join(f"{out[v]['by_period'][p].get('avgR_net', 0):+.3f}" for p in ("dev", "val", "test")) + f" | {round(eq):,} |")
import os; os.makedirs("results_ichicross", exist_ok=True)
json.dump(out, open("results_ichicross/summary.json", "w"), indent=1, ensure_ascii=False)
md = ["| نسخه | تعداد | وین‌ریت | R ناخالص | R خالص | PF | dev | val | test | ۱۰k با ریسک ۱٪ |", "|---|---|---|---|---|---|---|---|---|---|"] + rows
md.append(f"\nپایهٔ تصادفی (همون حد ضررها، ورود و جهت تصادفی): {out['random_baseline']}")
open("results_ichicross/SUMMARY.md", "w").write("\n".join(md)); print("\n".join(md))
