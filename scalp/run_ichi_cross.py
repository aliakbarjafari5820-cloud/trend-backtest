"""بک‌تست «بازگشت به کراس» ایچیموکو روی یک ارز، ۳ سال دادهٔ ۵ دقیقه‌ای فیوچرز بایننس.  python run_ichi_cross.py BTCUSDT"""
import io, sys, os, zipfile, datetime, requests, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from ichi_cross import backtest, random_baseline

SYM = sys.argv[1]; N_MONTHS = 36
URL = "https://data.binance.vision/data/futures/um/monthly/klines/{s}/5m/{s}-5m-{m}.zip"
d = datetime.date.today().replace(day=1); months = []
for _ in range(N_MONTHS):
    d = (d - datetime.timedelta(days=1)).replace(day=1); months.append(d.strftime("%Y-%m"))
def get(m):
    for _ in range(3):
        try:
            r = requests.get(URL.format(s=SYM, m=m), timeout=30)
            if r.status_code == 404: return None
            z = zipfile.ZipFile(io.BytesIO(r.content))
            x = pd.read_csv(z.open(z.namelist()[0]), header=None).iloc[:, :6]
            return x[pd.to_numeric(x[0], errors="coerce").notna()].astype(float)
        except Exception: pass
    return None
with ThreadPoolExecutor(8) as ex: parts = [p for p in ex.map(get, sorted(months)) if p is not None]
df = pd.concat(parts); df.columns = ["t", "o", "h", "l", "c", "v"]
df = df.drop_duplicates("t").sort_values("t").reset_index(drop=True)
print(SYM, len(df), "candles")
# نسخه‌ها (از قبل تعیین‌شده، بهینه نشده):
VARIANTS = {}
for sm in ("KJ", "SB", "NEAR", "FAR", "PA", "SW"):
    VARIANTS[sm] = dict(stop_mode=sm)                                   # قانون اصلی
    VARIANTS[sm + "_D1"] = dict(stop_mode=sm, max_dist_atr=1.0)         # + قیمت نزدیک کراس (≤ ۱ ATR)
    VARIANTS[sm + "_T3"] = dict(stop_mode=sm, trend3=True)              # + روند پرایس‌اکشنی هم‌جهت در ۵م/۱۵م/۱س
    VARIANTS[sm + "_T3_D1"] = dict(stop_mode=sm, trend3=True, max_dist_atr=1.0)
out = []
for name, kw in VARIANTS.items():
    R = backtest(df, **kw)
    if len(R): R["variant"], R["symbol"] = name, SYM; out.append(R)
    print(f"  {name}: {len(R)} trades, win {R.win.mean() if len(R) else 0:.2%}, net {R.R_net.mean() if len(R) else 0:+.3f}R", flush=True)
    if name == "NEAR":
        b = random_baseline(df, R)
        os.makedirs("out", exist_ok=True)
        pd.DataFrame({"R_net": b, "variant": "RANDOM", "symbol": SYM}).to_csv(f"out/rand_{SYM}.csv", index=False)
os.makedirs("out", exist_ok=True)
pd.concat(out).to_csv(f"out/ichicross_{SYM}.csv", index=False)
