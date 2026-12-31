"""تست نبود نگاه به آینده: نتیجه روی بخشی از داده باید با نتیجهٔ داده کامل (برای معامله‌های بسته‌شده در اون بخش) یکی باشه."""
import numpy as np, pandas as pd
from ichi_cross import backtest, signals
rng = np.random.default_rng(1); n = 6000
c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n))); c = np.round(c, 2)
o = np.r_[c[0], c[:-1]]; h = np.maximum(o, c) * (1 + rng.uniform(0, .002, n)); l = np.minimum(o, c) * (1 - rng.uniform(0, .002, n))
df = pd.DataFrame(dict(t=np.arange(n) * 300_000.0, o=o, h=np.round(h, 2), l=np.round(l, 2), c=c, v=1.0))
s_full, _ = signals(df); s_pre, _ = signals(df.iloc[:4000])
assert [x for x in s_full if x[0] < 4000] == s_pre, "signals differ on prefix"
for sm in ("KJ", "SB", "NEAR", "FAR"):
    F = backtest(df, sm); P = backtest(df.iloc[:4000].reset_index(drop=True), sm)
    cut = 3999 * 300_000.0
    a = F[F.exit_t < cut].reset_index(drop=True); b = P[P.exit_t < cut].reset_index(drop=True)
    assert len(a) == len(b) and np.allclose(a.R_net, b.R_net), sm
    print(sm, "ok", len(F), "trades, random-walk net", round(F.R_net.mean(), 3) if len(F) else None)
print("ALL OK")
