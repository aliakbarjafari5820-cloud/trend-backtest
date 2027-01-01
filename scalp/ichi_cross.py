"""ایچیموکو «بازگشت به کراس» — استراتژی علی‌اکبر، تایم ۵ دقیقه.

قوانین (همون‌طور که گفته شد، بدون بهینه‌سازی):
- تنکان(9) و کیجون(26) کراس می‌کنن.
  * کراس جابجایی: خط‌ها در یک کندل از هم رد می‌شن → سطح = نقطهٔ برخورد دو خط.
  * کراس برابری: خط‌ها چند کندل روی هم (برابر) می‌مونن و بعد جدا می‌شن → سطح = حد وسط همون محدودهٔ برابری.
- شرط روند: لحظهٔ کراس (کندل بسته‌شدهٔ کراس) کندل زیر هر دو خط و زیر سطح کراس باشه (برای سل)؛ برای بای برعکس.
- ورود: قیمت برمی‌گرده و سطح کراس رو لمس می‌کنه → سفارش لیمیت روی همون سطح پر می‌شه (تا کراس بعدی معتبره).
- حد ضرر: دقیقاً پشت آخرین «فلت» معتبر (کیجون یا سنکو B) که اون‌طرف ورود باشه + یه بافر خیلی کوچیک.
  نسخه‌ها: KJ = فقط فلت کیجون، SB = فقط فلت سنکو B، NEAR = نزدیک‌ترِ این دو، FAR = دورترِ این دو.
- حد سود: دو برابر حد ضرر (۲R).
- هم لانگ هم شورت، یک پوزیشن در لحظه.
هیچ دادهٔ آینده‌ای استفاده نمی‌شه: همه‌چیز روی کندل بسته‌شده حساب می‌شه و سفارش از کندل بعد فعال می‌شه.
"""
import numpy as np, pandas as pd

MAKER, TAKER, SLIP, FUND8H = 0.0002, 0.0005, 0.0002, 0.0001
FLAT_MIN = 5          # حداقل تعداد کندلی که خط باید صاف بمونه تا «فلت» حساب بشه
FLAT_LOOKBACK = 300   # فلت‌ها تا ۳۰۰ کندل قبل (۲۵ ساعت روی ۵ دقیقه) بررسی می‌شن
BUF_ATR = 0.05        # بافر پشت فلت = ۰.۰۵ ATR


def mid(h, l, n):
    return ((pd.Series(h).rolling(n).max() + pd.Series(l).rolling(n).min()) / 2).values


def atr(h, l, c, n=14):
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().values


def indicators(df):
    h, l, c = (df[x].values.astype(float) for x in "hlc")
    T, K = mid(h, l, 9), mid(h, l, 26)
    SB = mid(h, l, 52)     # سنکو B: مقدار حساب‌شده تا همین کندل (روی چارت ۲۶ کندل جلوتر رسم می‌شه، ولی همین الان دیده می‌شه)
    return T, K, SB, atr(h, l, c)


def flats_upto(x, i, lookback=FLAT_LOOKBACK, m=FLAT_MIN):
    """فلت‌های سری x که تا کندل i (شامل) تموم یا ادامه دارن: لیست (مقدار، کندل آخر) از جدید به قدیم."""
    j0 = max(0, i - lookback); out = []; j = i
    while j >= j0:
        v = x[j]
        if np.isnan(v): break
        k = j
        while k - 1 >= j0 and x[k - 1] == v: k -= 1
        if j - k + 1 >= m: out.append((v, j))
        j = k - 1
    return out


def find_stop(x, i, entry, d):
    """آخرین (جدیدترین) فلت که اون‌طرف ورود باشه: برای سل بالای ورود، برای بای پایین ورود."""
    for v, _ in flats_upto(x, i):
        if (d == -1 and v > entry) or (d == 1 and v < entry): return v
    return np.nan


def swings(h, l, k=2):
    """سقف/کف فرکتال (k کندل هر طرف). تأیید k کندل بعد → (اندیس تأیید، اندیس سوئینگ، قیمت)."""
    n = len(h); SH = []; SL = []
    for j in range(k, n - k):
        if h[j] > h[j - k:j].max() and h[j] >= h[j + 1:j + k + 1].max(): SH.append((j + k, j, h[j]))
        if l[j] < l[j - k:j].min() and l[j] <= l[j + 1:j + k + 1].min(): SL.append((j + k, j, l[j]))
    return SH, SL


def pa_trend(df, k=2):
    """روند پرایس‌اکشنی برای هر کندل (با اطلاعات تا همون کندل): +1 سقف و کف بالاتر، -1 سقف و کف پایین‌تر، 0 نامشخص."""
    h, l = df["h"].values.astype(float), df["l"].values.astype(float)
    SH, SL = swings(h, l, k); n = len(h); tr = np.zeros(n)
    ev = sorted([(c_, 0, p) for c_, _, p in SH] + [(c_, 1, p) for c_, _, p in SL])
    hs, ls = [], []; cur = 0; e = 0
    for i in range(n):
        while e < len(ev) and ev[e][0] <= i:
            (hs if ev[e][1] == 0 else ls).append(ev[e][2]); e += 1
            if len(hs) >= 2 and len(ls) >= 2:
                cur = 1 if hs[-1] > hs[-2] and ls[-1] > ls[-2] else (-1 if hs[-1] < hs[-2] and ls[-1] < ls[-2] else 0)
        tr[i] = cur
    return tr


def resample(df5, minutes):
    ms = minutes * 60_000
    g = df5.groupby((df5.t // ms).astype(np.int64))
    return pd.DataFrame(dict(t=g.t.first(), o=g.o.first(), h=g.h.max(), l=g.l.min(), c=g.c.last())).reset_index(drop=True), ms


HIGHER = {5: (15, 60), 15: (60, 240), 60: (240, 1440)}   # تایم اصلی → دو تایم بالاتر برای فیلتر روند


def mtf_trend(df5, base=None):
    """روند پرایس‌اکشنی تایم اصلی و دو تایم بالاتر روی هر کندل (فقط کندل‌های بسته‌شدهٔ تایم بالا)."""
    if base is None: base = int(round((df5.t.values[1] - df5.t.values[0]) / 60_000)) if len(df5) > 1 else 5
    base = min(HIGHER, key=lambda b: abs(b - base))
    out = [pa_trend(df5)]
    t5_close = df5.t.values + base * 60_000
    for m in HIGHER[base]:
        d, ms = resample(df5, m); tr = pa_trend(d)
        close_t = d.t.values // ms * ms + ms
        idx = np.searchsorted(close_t, t5_close, side="right") - 1
        out.append(np.where(idx >= 0, tr[np.clip(idx, 0, None)], 0))
    return np.vstack(out)


def sr_level(h, l, SH, SL, i, entry, d, A, lookback=FLAT_LOOKBACK, touches=2, tol=0.25):
    """سطح حمایت/مقاومت معتبر پرایس‌اکشنی: حداقل ۲ سوئینگ (تأییدشده تا کندل i) در فاصلهٔ tol×ATR از هم.
    برای سل نزدیک‌ترین مقاومت معتبر بالای ورود، برای بای نزدیک‌ترین حمایت معتبر پایین ورود."""
    pts = [p for c_, j, p in (SH if d == -1 else SL) if c_ <= i and j >= i - lookback]
    pts = [p for p in pts if (p > entry if d == -1 else p < entry)]
    best = np.nan
    for p in pts:
        cnt = sum(1 for q in pts if abs(q - p) <= tol * A)
        if cnt >= touches:
            lvl = max(q for q in pts if abs(q - p) <= tol * A) if d == -1 else min(q for q in pts if abs(q - p) <= tol * A)
            if np.isnan(best) or abs(lvl - entry) < abs(best - entry): best = lvl
    return best


def htf_pa(df5, minutes, base=5):
    d, ms = resample(df5, minutes); tr = pa_trend(d)
    close_t = d.t.values // ms * ms + ms
    idx = np.searchsorted(close_t, df5.t.values + base * 60_000, side="right") - 1
    return np.where(idx >= 0, tr[np.clip(idx, 0, None)], 0)


def cloud_trend(df5, minutes, base=5):
    """روند ابر ایچیموکو روی تایم بالا: +1 کلوز بالای ابر، -1 زیر ابر، 0 داخل ابر. فقط کندل‌های بسته‌شده."""
    d, ms = resample(df5, minutes)
    h, l, c = d.h.values, d.l.values, d.c.values
    T, K = mid(h, l, 9), mid(h, l, 26)
    SA = np.r_[np.full(26, np.nan), ((T + K) / 2)[:-26]]        # ابر جاری = مقدار ۲۶ کندل قبل
    SB = np.r_[np.full(26, np.nan), mid(h, l, 52)[:-26]]
    top, bot = np.fmax(SA, SB), np.fmin(SA, SB)
    tr = np.where(c > top, 1, np.where(c < bot, -1, 0)); tr[np.isnan(top)] = 0
    close_t = d.t.values // ms * ms + ms
    idx = np.searchsorted(close_t, df5.t.values + base * 60_000, side="right") - 1
    return np.where(idx >= 0, tr[np.clip(idx, 0, None)], 0)


def signals(df):
    """کراس‌ها روی کندل بسته‌شده: لیست (کندل کراس i، جهت d، سطح ورود)."""
    T, K, SB, A = indicators(df)
    c = df["c"].values.astype(float)
    n = len(c); out = []
    last_sign = 0; eq_start = -1
    for i in range(1, n):
        if np.isnan(T[i]) or np.isnan(K[i]): continue
        diff = T[i] - K[i]
        s = 0 if diff == 0 else (1 if diff > 0 else -1)
        if s == 0:
            if eq_start < 0: eq_start = i
            continue
        if last_sign != 0 and s != last_sign:
            if eq_start >= 0:                      # کراس برابری: حد وسط محدودهٔ برابری
                kind = "eq"; level = float(np.mean(K[eq_start:i]))
            else:                                  # کراس جابجایی: نقطهٔ برخورد دو خط بین کندل i-1 و i
                kind = "x"; d0 = T[i - 1] - K[i - 1]; d1 = diff
                f = d0 / (d0 - d1); level = K[i - 1] + f * (K[i] - K[i - 1])
            d = s                                   # s=+1 → تنکان بالای کیجون رفت → بای؛ s=-1 → سل
            ok = (c[i] < min(T[i], K[i]) and c[i] < level) if d == -1 else (c[i] > max(T[i], K[i]) and c[i] > level)
            out.append((i, d, level, kind, ok))
        last_sign = s; eq_start = -1
    return out, (T, K, SB, A)


def backtest(df, stop_mode="NEAR", rr=2.0, min_stop=0.0, max_dist_atr=None, trend3=False, pos="close", be=False, base=5, htf=None, exit_mode="tp", htf2=None, _cache={}):
    """pos: موقعیت سطح کراس نسبت به کندل کراس — close: فقط کلوز اون‌طرف، body: کل بدنه، candle: کل کندل با سایه.
    be: وقتی قیمت به ۵۰٪ تارگت رسید، حد ضرر میاد روی نقطهٔ ورود (ریسک‌فری)."""
    """max_dist_atr: اگه داده بشه، فقط کراس‌هایی که لحظهٔ کراس، قیمت (کلوز) حداکثر این‌قدر ATR از سطح کراس فاصله داره."""
    o, h, l, c, t = (df[x].values.astype(float) for x in "ohlct")
    sig, (T, K, SB, A) = signals(df)
    n = len(c); rows = []
    pos_until = -1
    key = (len(df), float(t[0]), float(t[-1]), float(c.sum()))
    if key not in _cache: _cache.clear(); _cache[key] = (mtf_trend(df, base), swings(h, l))
    TR3, (SH, SLw) = _cache[key]
    if htf is not None:
        hk = ("htf", htf) + key
        if hk not in _cache: _cache[hk] = cloud_trend(df, htf[1], base) if htf[0] == "cloud" else htf_pa(df, htf[1], base)
        HT = _cache[hk]
    if htf2 is not None:
        hk2 = ("htf", htf2) + key
        if hk2 not in _cache: _cache[hk2] = cloud_trend(df, htf2[1], base) if htf2[0] == "cloud" else htf_pa(df, htf2[1], base)
        HT2 = _cache[hk2]
    for si, (i, d, lvl, kind, ok) in enumerate(sig):
        if not ok or i <= pos_until or np.isnan(A[i]): continue
        if pos == "body" and not (max(o[i], c[i]) < lvl if d == -1 else min(o[i], c[i]) > lvl): continue
        if pos == "candle" and not (h[i] < lvl if d == -1 else l[i] > lvl): continue
        if max_dist_atr is not None and abs(c[i] - lvl) > max_dist_atr * A[i]: continue
        nxt = sig[si + 1][0] if si + 1 < len(sig) else n     # سفارش تا کراس بعدی معتبره
        # حد ضرر با اطلاعات تا کندل کراس
        kj, sb = find_stop(K, i, lvl, d), find_stop(SB, i, lvl, d)
        if trend3 and not (TR3[:, i] == d).all(): continue
        if htf is not None and HT[i] != d: continue
        if htf2 is not None and HT2[i] != d: continue
        cand = {"KJ": kj, "SB": sb}
        if stop_mode == "PA": cand["PA"] = sr_level(h, l, SH, SLw, i, lvl, d, A[i])
        if stop_mode == "SW":   # آخرین سقف (برای سل) یا کف (برای بای) تأییدشده که اون‌طرف ورود باشه
            pts = [(j, p) for c_, j, p in (SH if d == -1 else SLw) if c_ <= i and (p > lvl if d == -1 else p < lvl)]
            cand["SW"] = max(pts)[1] if pts else np.nan
        if stop_mode in cand: fl = cand[stop_mode]
        else:
            vals = [v for v in (kj, sb) if not np.isnan(v)]
            if not vals: continue
            dist = [abs(v - lvl) for v in vals]
            fl = vals[int(np.argmin(dist))] if stop_mode == "NEAR" else vals[int(np.argmax(dist))]
        if np.isnan(fl): continue
        sl = fl - d * BUF_ATR * A[i]
        risk = abs(lvl - sl)
        if risk <= 0 or risk / lvl < min_stop: continue
        tp = lvl + d * rr * risk
        # پر شدن سفارش لیمیت از کندل بعد
        k = -1; e = lvl
        for j in range(i + 1, min(nxt + 1, n)):
            if d == -1 and h[j] >= lvl: k = j; e = max(lvl, o[j]); break
            if d == 1 and l[j] <= lvl: k = j; e = min(lvl, o[j]); break
        if k < 0: continue
        # مدیریت: روی کندل ورود فقط حد ضرر چک می‌شه (محافظه‌کارانه)، بعد اگه هر دو خوردن → حد ضرر
        xi = -1; xp = 0.0; win = 0; csl = sl; half = e + d * 0.5 * abs(tp - e)
        for j in range(k, n):
            if j > k and ((d == 1 and o[j] <= csl) or (d == -1 and o[j] >= csl)): xi, xp = j, o[j]; break
            if (d == 1 and l[j] <= csl) or (d == -1 and h[j] >= csl): xi, xp = j, csl; break
            if exit_mode == "tp" and j > k and ((d == 1 and h[j] >= tp) or (d == -1 and l[j] <= tp)): xi, xp, win = j, tp, 1; break
            if exit_mode == "trail" and j + 1 < n and ((d == 1 and c[j] < K[j]) or (d == -1 and c[j] > K[j])):
                xi, xp = j + 1, o[j + 1]; win = int((xp - e) * d > 0); break      # خروج با بسته شدن کندل اون‌طرف کیجون
            if be and j > k and ((d == 1 and h[j] >= half) or (d == -1 and l[j] <= half)): csl = e   # از کندل بعد ریسک‌فری
        if xi < 0: break
        rows.append((t[i], t[k], t[xi], d, kind, e, sl, tp, xp, win))
        pos_until = xi
    R = pd.DataFrame(rows, columns=["sig_t", "entry_t", "exit_t", "side", "cross", "entry", "sl", "tp", "exit", "win"])
    if not len(R): return R
    R["risk"] = (R.entry - R.sl).abs(); R["stop_pct"] = R.risk / R.entry   # sl = حد ضرر اولیه
    hours = (R.exit_t - R.entry_t) / 3.6e6
    exit_cost = np.where((R.win == 1) & ((R.exit - R.tp).abs() < 1e-12), MAKER, TAKER + SLIP)
    R["R_gross"] = (R.exit - R.entry) * R.side / R.risk
    R["cost_R"] = (MAKER + exit_cost + FUND8H * hours / 8) / R.stop_pct
    R["R_net"] = R.R_gross - R.cost_R
    R["hours"] = hours
    return R


def random_baseline(df, R, seed=0):
    """همون تعداد معامله، همون فاصلهٔ حد ضرر و ۲R، ولی ورود در زمان و جهت تصادفی (ورود مارکت)."""
    rng = np.random.default_rng(seed)
    o, h, l, t = (df[x].values.astype(float) for x in "ohlt")
    n = len(o); out = []
    for sp in R.stop_pct.values:
        k = int(rng.integers(100, n - 2)); d = 1 if rng.random() < .5 else -1
        e = o[k]; risk = e * sp; sl = e - d * risk; tp = e + d * 2 * risk; r = None
        for j in range(k, n):
            if (d == 1 and l[j] <= sl) or (d == -1 and h[j] >= sl): r = -1.0; break
            if (d == 1 and h[j] >= tp) or (d == -1 and l[j] <= tp): r = 2.0; break
        if r is None: continue
        cost = (TAKER + SLIP + (MAKER if r > 0 else TAKER + SLIP)) / sp
        out.append(r - cost)
    return np.array(out)
