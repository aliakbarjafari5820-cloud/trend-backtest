"""بک‌تست «بازگشت به کراس» ایچیموکو روی یک ارز، ۳ سال دادهٔ ۵ دقیقه‌ای فیوچرز بایننس.  python run_ichi_cross.py BTCUSDT"""
import io, sys, os, zipfile, datetime, requests, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from ichi_cross import backtest, random_baseline

SYM = sys.argv[1]; N_MONTHS = int(os.environ.get("N_MONTHS", "36"))
TF = os.environ.get("TF", "5m"); BASE = {"5m": 5, "15m": 15, "1h": 60}[TF]
URL = "https://data.binance.vision/data/futures/um/monthly/klines/{s}/%s/{s}-%s-{m}.zip" % (TF, TF)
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
if not parts: print(SYM, "no data"); sys.exit(0)
df = pd.concat(parts); df.columns = ["t", "o", "h", "l", "c", "v"]
df = df.drop_duplicates("t").sort_values("t").reset_index(drop=True)
print(SYM, TF, len(df), "candles")
if len(df) < 288 * 120: print(SYM, "insufficient history"); sys.exit(0)
# نسخه‌ها (از قبل تعیین‌شده، بهینه نشده):
VARIANTS = {}
MODE = os.environ.get("MODE", "grid")
if MODE == "oou":
    # تست روی ارزهای دیده‌نشده: فقط نسخهٔ نهایی، بدون هیچ تغییری
    VARIANTS["SW_C_cp4h_3R_S5"] = dict(stop_mode="SW", pos="candle", htf=("cloud", 240), htf2=("pa", 240), rr=3.0, min_stop=0.005, base=BASE)
elif MODE == "improve":
    # دور بهبود ۵ دقیقه: پایه = استاپ پشت آخرین سقف/کف + کراس بالای/زیر کل کندل.
    # فرضیه‌ها از قبل تعیین شدن (از تست‌های قبلی): فیلتر روند تایم بالا، خروج بزرگ‌تر/متحرک، حذف استاپ‌های خیلی کوچیک.
    # انتخاب فقط روی ۶۰٪ اول داده (dev)؛ val و test بعداً فقط برای تأیید نگاه می‌شن.
    HTF = {"none": None, "c4h": ("cloud", 240), "c1h": ("cloud", 60), "p4h": ("pa", 240)}
    EXIT = {"2R": dict(rr=2.0), "3R": dict(rr=3.0), "TR": dict(rr=2.0, exit_mode="trail")}
    for hn, hv in HTF.items():
        for en, ev in EXIT.items():
            for ms in (0.0, 0.003):
                VARIANTS[f"SW_C_{hn}_{en}" + ("_S3" if ms else "")] = dict(stop_mode="SW", pos="candle", htf=hv, min_stop=ms, base=BASE, **ev)
elif MODE == "improve2":
    # دور ۲ بهبود: بهترین‌های دور ۱ روی dev (فیلتر ۴ساعته + ۳R + حذف استاپ کوچیک) → استاپ حداقل بزرگ‌تر و ترکیب دو فیلتر ۴ساعته
    H = {"c4h": (("cloud", 240), None), "p4h": (("pa", 240), None), "cp4h": (("cloud", 240), ("pa", 240))}
    for hn, (h1, h2) in H.items():
        for rr in (2.0, 3.0):
            for ms in (0.003, 0.005, 0.008):
                VARIANTS[f"SW_C_{hn}_{int(rr)}R_S{int(ms*1000)}"] = dict(stop_mode="SW", pos="candle", htf=h1, htf2=h2, rr=rr, min_stop=ms, base=BASE)
else:
  for sm in ("KJ", "SB", "FAR", "PA", "SW"):
    for ps, pn in (("body", "B"), ("candle", "C")):
        for be in (False, True):
            for t3 in (False, True):
                VARIANTS[f"{sm}_{pn}" + ("_BE" if be else "") + ("_T3" if t3 else "")] = dict(stop_mode=sm, pos=ps, be=be, trend3=t3, base=BASE)
out = []
for name, kw in VARIANTS.items():
    R = backtest(df, **kw)
    if len(R): R["variant"], R["symbol"] = f"{TF}_{name}", SYM; out.append(R)
    print(f"  {name}: {len(R)} trades, win {R.win.mean() if len(R) else 0:.2%}, net {R.R_net.mean() if len(R) else 0:+.3f}R", flush=True)
    if name in ("SB_B", "SW_C_none_2R", "SW_C_c4h_3R_S3", "SW_C_cp4h_3R_S5"):
        b = random_baseline(df, R)
        os.makedirs("out", exist_ok=True)
        pd.DataFrame({"R_net": b, "variant": "RANDOM", "symbol": SYM}).to_csv(f"out/rand_{TF}_{SYM}.csv", index=False)
os.makedirs("out", exist_ok=True)
pd.concat(out).to_csv(f"out/ichicross_{TF}_{SYM}.csv", index=False)
