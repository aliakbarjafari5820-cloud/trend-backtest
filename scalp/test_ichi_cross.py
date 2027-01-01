"""تست نبود نگاه به آینده: نتیجه روی بخشی از داده باید با نتیجهٔ داده کامل (برای معامله‌های بسته‌شده در اون بخش) یکی باشه."""
import numpy as np, pandas as pd
from ichi_cross import backtest, signals
rng = np.random.default_rng(1); n = 6000
c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n))); c = np.round(c, 2)
o = np.r_[c[0], c[:-1]]; h = np.maximum(o, c) * (1 + rng.uniform(0, .002, n)); l = np.minimum(o, c) * (1 - rng.uniform(0, .002, n))
df = pd.DataFrame(dict(t=np.arange(n) * 300_000.0, o=o, h=np.round(h, 2), l=np.round(l, 2), c=c, v=1.0))
s_full, _ = signals(df); s_pre, _ = signals(df.iloc[:4000])
assert [x for x in s_full if x[0] < 4000] == s_pre, "signals differ on prefix"
from ichi_cross import mtf_trend
T_full = mtf_trend(df); T_pre = mtf_trend(df.iloc[:4000])
assert (T_full[:, :4000] == T_pre).all(), "mtf trend lookahead"
for sm in ("KJ", "SB", "NEAR", "FAR", "PA", "SW"):
  for t3 in (False, True):
    F = backtest(df, sm, trend3=t3, pos="body", be=True); P = backtest(df.iloc[:4000].reset_index(drop=True).copy(), sm, trend3=t3, pos="body", be=True)
    cut = 3999 * 300_000.0
    a = F[F.exit_t < cut].reset_index(drop=True); b = P[P.exit_t < cut].reset_index(drop=True)
    assert len(a) == len(b) and np.allclose(a.R_net, b.R_net), sm
    print(sm, "ok", len(F), "trades, random-walk net", round(F.R_net.mean(), 3) if len(F) else None)
print("ALL OK")

# تست تایم ۱۵ دقیقه (سری با فاصلهٔ ۱۵ دقیقه)
df15 = df.copy(); df15["t"] = np.arange(n) * 900_000.0
A = mtf_trend(df15, 15); B = mtf_trend(df15.iloc[:4000], 15)
assert (A[:, :4000] == B).all(), "15m mtf lookahead"
F = backtest(df15, "SW", trend3=True, base=15, pos="body"); print("15m ok", len(F))
print("ALL OK 15m")

for hv in (("cloud", 240), ("pa", 240), ("cloud", 60)):
    for em in ("tp", "trail"):
        F = backtest(df, "SW", pos="candle", htf=hv, exit_mode=em); P = backtest(df.iloc[:4000].reset_index(drop=True).copy(), "SW", pos="candle", htf=hv, exit_mode=em)
        cut = 3999 * 300_000.0
        a = F[F.exit_t < cut].reset_index(drop=True) if len(F) else F; b = P[P.exit_t < cut].reset_index(drop=True) if len(P) else P
        assert len(a) == len(b) and (len(a) == 0 or np.allclose(a.R_net, b.R_net)), (hv, em)
        print(hv, em, "ok", len(F))
print("ALL OK improve")
