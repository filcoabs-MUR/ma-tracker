#!/usr/bin/env python3
"""
ma_tracker.py — 主題股均線 / 賣壓追蹤（每日盤後更新）

每檔計算：
  收盤、距20MA%、距50MA%、20MA/50MA 方向(近5日)、距一年高點%、20日漲跌%、
  RSI14、近25日出貨日數、量比(近5日均量/前50日均量)
賣壓判讀：
  🟢輕  站上50MA
  🟠中  跌破50MA，但50MA仍上揚（或跌幅未達-30%）
  🔴重  跌破50MA + 50MA下彎 + 距一年高點跌逾30%
篩選條件：站上50MA 且 RSI14 < 70 → ✅（欄位 entry_ok）

輸出（皆在 ./output/）：
  latest.html          手機好讀的分類報表
  latest.csv           本次結果
  daily/ma_YYYY-MM-DD.csv
  history.csv          歷史累積（run_date+ticker 去重）
  alerts_YYYY-MM-DD.txt 新站上 / 新跌破 50MA 清單

用法：
  python ma_tracker.py           # 跑全部
  python ma_tracker.py --open    # 跑完自動開啟 HTML
僅為數據整理，不構成投資建議。
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

BASE = Path(__file__).resolve().parent
OUT = BASE / "output"
DAILY = OUT / "daily"
FUNDAMENTALS = BASE / "saas_fundamentals.json"
SALES_CATS = ["資安"]  # 這些分類自動加 EV/Sales 區塊（Yahoo 分析師共識）
SALES_CACHE = OUT / "sales_valuation.json"  # 抓不到時沿用上次的值

# ───────────────────────── 追蹤清單（分類） ─────────────────────────
WATCHLIST: dict[str, dict[str, str]] = {
    "指數": {
        "VOO": "S&P500 VOO", "^NDX": "那斯達克100", "^SOX": "費半", "^TWII": "加權指數",
    },
    "CPU": {
        "AMD": "AMD", "INTC": "Intel", "ARM": "Arm",
    },
    "載板": {
        "4062.T": "Ibiden", "3037.TW": "欣興", "3189.TW": "景碩", "ATS.VI": "AT&S",
    },
    "記憶體/儲存": {
        "MU": "Micron", "STX": "Seagate",
    },
    "光通訊(美)": {
        "LITE": "Lumentum", "COHR": "Coherent", "AXTI": "AXT", "GLW": "康寧",
        "TSEM": "Tower Semi", "CIEN": "Ciena", "CRDO": "Credo",
        "SMTC": "Semtech", "MXL": "MaxLinear", "NOK": "Nokia",
    },
    "光通訊/連接(台)": {
        "3533.TW": "嘉澤", "6715.TW": "嘉基", "3665.TW": "貿聯-KY",
        "3081.TWO": "聯亞", "6442.TW": "光聖", "2455.TW": "全新",
    },
    "AI晶片/ASIC": {
        "NVDA": "Nvidia", "AVGO": "Broadcom", "MRVL": "Marvell", "2454.TW": "聯發科",
    },
    "晶圓代工/設備/測試": {
        "TSM": "台積電ADR", "2330.TW": "台積電", "ASML": "ASML", "AMAT": "Applied Mat",
        "ONTO": "Onto", "TER": "Teradyne", "KEYS": "Keysight",
    },
    "電力/VPD": {
        "VRT": "Vertiv", "BE": "Bloom Energy", "2308.TW": "台達電", "VICR": "Vicor",
    },
    "伺服器/EMS": {
        "CLS": "Celestica",
    },
    "軟體/資安/Agent": {
        "PLTR": "Palantir", "NET": "Cloudflare", "CRWD": "CrowdStrike", "PANW": "Palo Alto",
    },
    "資安": {
        "ZS": "Zscaler", "FTNT": "Fortinet", "CHKP": "Check Point", "CSCO": "Cisco",
        "NTSK": "Netskope", "OKTA": "Okta", "SAIL": "SailPoint", "RBRK": "Rubrik",
        "CVLT": "Commvault", "FROG": "JFrog", "GTLB": "GitLab",
    },
    "AI雲/模型": {
        "CRWV": "CoreWeave", "ANT": "Anthropic",
    },
    "大型科技CSP": {
        "MSFT": "Microsoft", "AAPL": "Apple", "AMZN": "Amazon", "GOOG": "Google", "META": "Meta",
        "TSLA": "Tesla",
    },
}
# 註：Samtec 為未上市公司，無法追蹤。

# ───────────────────────── 抓資料 ─────────────────────────
def _split(raw: pd.DataFrame, tickers: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    if raw is None or raw.empty:
        return out
    if isinstance(raw.columns, pd.MultiIndex):
        lv0 = set(raw.columns.get_level_values(0))
        for t in tickers:
            if t in lv0:
                df = raw[t].dropna(subset=["Close"])
                if not df.empty:
                    out[t] = df
    elif len(tickers) == 1:
        df = raw.dropna(subset=["Close"])
        if not df.empty:
            out[tickers[0]] = df
    return out


def fetch_all(tickers: list[str]) -> dict[str, pd.DataFrame]:
    raw = yf.download(tickers, period="1y", interval="1d", group_by="ticker",
                      auto_adjust=False, threads=True, progress=False)
    data = _split(raw, tickers)
    missing = [t for t in tickers if t not in data]
    for t in missing:  # 個別重試
        for _ in range(2):
            try:
                r = yf.download(t, period="1y", interval="1d", auto_adjust=False,
                                progress=False)
                if isinstance(r.columns, pd.MultiIndex):
                    r.columns = r.columns.get_level_values(0)
                r = r.dropna(subset=["Close"])
                if not r.empty:
                    data[t] = r
                    break
            except Exception:
                pass
            time.sleep(1.5)
    return data

# ───────────────────────── 指標 ─────────────────────────
def rsi14(c: pd.Series) -> float:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return float((100 - 100 / (1 + rs)).iloc[-1])


def metrics(df: pd.DataFrame) -> dict | None:
    c = df["Close"].astype(float)
    v = df["Volume"].astype(float).fillna(0) if "Volume" in df else pd.Series(0, index=c.index)
    if len(c) < 70:
        return None
    p = c.iloc[-1]
    ma20, ma50 = c.rolling(20).mean(), c.rolling(50).mean()
    m20, m50 = ma20.iloc[-1], ma50.iloc[-1]
    hi = c.max()

    dist = 0
    for i in range(len(c) - 25, len(c)):
        if c.iloc[i] < c.iloc[i - 1] * 0.998 and v.iloc[i] > v.iloc[i - 1]:
            dist += 1
    v5, v50 = v.iloc[-5:].mean(), v.iloc[-55:-5].mean()

    vs20 = (p / m20 - 1) * 100
    vs50 = (p / m50 - 1) * 100
    up20 = m20 > ma20.iloc[-6]
    up50 = m50 > ma50.iloc[-6]
    dd = (p / hi - 1) * 100
    r = rsi14(c)

    if vs50 > 0:
        rating = "🟢輕"
    elif (not up50) and dd <= -30:
        rating = "🔴重"
    else:
        rating = "🟠中"

    return {
        "date": c.index[-1].strftime("%Y-%m-%d"),
        "close": round(float(p), 2),
        "vs20": round(vs20, 1),
        "vs50": round(vs50, 1),
        "ma20_dir": "↑" if up20 else "↓",
        "ma50_dir": "↑" if up50 else "↓",
        "dd_1y": round(dd, 1),
        "ret20": round((p / c.iloc[-21] - 1) * 100, 1),
        "rsi": round(r, 1),
        "dist_days": dist,
        "vol_ratio": round(v5 / v50, 2) if v50 > 0 else np.nan,
        "above20": vs20 > 0,
        "above50": vs50 > 0,
        "rating": rating,
        "entry_ok": "✅" if (vs50 > 0 and r < 70) else "",
    }

# ───────────────────────── 報表 ─────────────────────────
def build_table(results: pd.DataFrame) -> pd.DataFrame:
    order = {k: i for i, k in enumerate(WATCHLIST)}
    results["_o"] = results["category"].map(order)
    return results.sort_values(["_o", "vs50"], ascending=[True, False]).drop(columns="_o")


def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df[df["category"] != "指數"].groupby("category", sort=False)
    s = pd.DataFrame({
        "檔數": g.size(),
        "站上50MA": g["above50"].sum().astype(int),
        "站上20MA": g["above20"].sum().astype(int),
        "平均距50MA%": g["vs50"].mean().round(1),
        "🔴重": g["rating"].apply(lambda x: (x == "🔴重").sum()),
    })
    return s.sort_values("平均距50MA%", ascending=False)


def diff_alerts(cur: pd.DataFrame, prev_path: Path) -> list[str]:
    if not prev_path.exists():
        return []
    prev = pd.read_csv(prev_path).set_index("ticker")
    if "above50" not in prev.columns:  # 舊檔是 60MA 欄位，跨均線比對沒有意義
        return []
    msgs = []
    for _, r in cur.iterrows():
        t = r["ticker"]
        if t not in prev.index or r["date"] == prev.loc[t, "date"]:
            continue
        was = bool(prev.loc[t, "above50"])
        if r["above50"] and not was:
            msgs.append(f"⬆️ 新站上50MA  {r['name']}({t})  距50MA {r['vs50']:+.1f}%")
        elif (not r["above50"]) and was:
            msgs.append(f"⬇️ 新跌破50MA  {r['name']}({t})  距50MA {r['vs50']:+.1f}%")
    return msgs


def _cls(v: float) -> str:
    return "pos" if v > 0 else "neg" if v < 0 else ""


def _num(v, fmt: str = "{:+.1f}") -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt.format(v)


def _bar(v: float, scale: float = 30.0) -> str:
    """以 0 為中心的小長條，±scale% 封頂"""
    w = min(abs(v), scale) / scale * 50
    side = "r" if v >= 0 else "l"
    return f"<i class='bar'><i class='{side} {_cls(v)}' style='width:{w:.1f}%'></i></i>"


RATING_PILL = {"🟢輕": ("lt", "賣壓輕"), "🟠中": ("md", "賣壓中"), "🔴重": ("hv", "賣壓重")}

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--fg:#16181d;--mut:#6b7280;--line:#e7e9ee;--soft:#f1f3f6;
--pos:#d6312f;--neg:#16a34a;--acc:#2563eb;--amb:#b45309;--ambbg:#fef3c7;--vio:#7c3aed;--viobg:#ede9fe;--accbg:#dbeafe}
@media(prefers-color-scheme:dark){:root{--bg:#0e1013;--card:#171a1f;--fg:#e8eaee;--mut:#8b93a1;--line:#262a31;--soft:#1e2228;
--pos:#f05252;--neg:#34d399;--acc:#60a5fa;--amb:#fbbf24;--ambbg:#3a2c0d;--vio:#a78bfa;--viobg:#2a2140;--accbg:#172a4a}}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,BlinkMacSystemFont,"PingFang TC","Noto Sans TC","Microsoft JhengHei",sans-serif;-webkit-font-smoothing:antialiased}
.wrap{max-width:1080px;margin:0 auto;padding:20px 16px 48px}
.num,.px,.m,.stat b{font-variant-numeric:tabular-nums}
header h1{font-size:22px;margin:0;letter-spacing:.02em}
header .sub{color:var(--mut);font-size:13px;margin-top:4px}
header .nav{font-size:14px;margin-top:6px}header .nav a{color:var(--acc);text-decoration:none}header .nav a:hover{text-decoration:underline}
.pos{color:var(--pos)}.neg{color:var(--neg)}.mut{color:var(--mut)}.acc{color:var(--acc)}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin-top:14px}
h2{font-size:15px;margin:0 0 10px;display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}
h2 small{font-weight:400;color:var(--mut);font-size:12px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:16px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 12px}
.stat span{display:block;color:var(--mut);font-size:12px}.stat b{font-size:22px}
.stat b small{font-size:13px;color:var(--mut);font-weight:500}
.idx{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:10px}
.ix{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 12px}
.ix .t{font-size:12px;color:var(--mut)}.ix .c{font-size:17px;font-weight:600;margin:2px 0}
.ix .d{font-size:12px;display:flex;gap:10px;flex-wrap:wrap}.ix .d span{white-space:nowrap}
.alert{border-color:var(--acc);background:var(--accbg)}
.alert ul{margin:0;padding-left:18px}
.sec{display:grid;grid-template-columns:minmax(120px,1.3fr) 100px minmax(120px,2fr) 60px;gap:6px 12px;align-items:center}
.sec>div{padding:5px 0;border-bottom:1px solid var(--line)}
.sec .hd{color:var(--mut);font-size:12px;border-bottom:1px solid var(--line)}
.sec a{color:inherit;text-decoration:none}.sec a:hover{text-decoration:underline}
.kn{display:flex;align-items:center;gap:6px;justify-content:flex-end}
.dots{display:flex;gap:2px}.dots i{width:7px;height:7px;border-radius:50%;background:var(--line)}
.dots i.on{background:var(--pos)}
.bar{position:relative;display:block;height:8px;background:var(--soft);border-radius:4px;min-width:60px}
.bar::after{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:var(--mut);opacity:.5}
.bar i{position:absolute;top:0;bottom:0;border-radius:4px}
.bar i.r{left:50%}.bar i.l{right:50%}
.bar i.pos{background:var(--pos)}.bar i.neg{background:var(--neg)}
.right{text-align:right}
nav.chips{position:sticky;top:0;z-index:5;background:var(--bg);padding:10px 0 8px;margin-top:8px;display:flex;gap:6px;overflow-x:auto;scrollbar-width:none}
nav.chips::-webkit-scrollbar{display:none}
.chip{flex:none;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:999px;padding:5px 12px;font-size:13px;cursor:pointer;text-decoration:none;font-family:inherit}
.chip.on{background:var(--fg);color:var(--bg);border-color:var(--fg)}
.chip.sep{border:none;background:none;padding:5px 2px;color:var(--line);cursor:default}
.rows .row{display:grid;grid-template-columns:minmax(130px,1.6fr) 84px 58px 120px 40px 52px 58px 40px 40px 46px 132px;gap:0 8px;align-items:center;padding:8px 0;border-bottom:1px solid var(--line)}
.rows .row:last-child{border-bottom:none}
.rows .hdr{color:var(--mut);font-size:12px;padding-top:0}
.ms{display:contents}
.m,.px{text-align:right}
.m50{display:flex;align-items:center;gap:6px;justify-content:flex-end}.m50 .bar{flex:1}
.nm b{display:block;font-weight:600}.nm span{color:var(--mut);font-size:12px}
.pill{display:inline-block;font-size:12px;padding:1px 8px;border-radius:999px;white-space:nowrap}
.pill.lt{background:var(--soft);color:var(--mut)}
.pill.md{background:var(--ambbg);color:var(--amb)}
.pill.hv{background:var(--viobg);color:var(--vio);font-weight:600}
.pill.ok{background:var(--accbg);color:var(--acc);font-weight:600}
.st{display:flex;gap:4px;justify-content:flex-end;flex-wrap:wrap}
details{margin-top:18px;color:var(--mut);font-size:13px}
details summary{cursor:pointer}
section.cat{scroll-margin-top:56px}
details.fund{margin-top:12px;border-top:1px solid var(--line);padding-top:10px;color:var(--fg);font-size:14px}
details.fund>summary{font-weight:600;color:var(--acc)}
.ftw{overflow-x:auto;margin-top:10px}
.hint{display:none;color:var(--mut);font-size:12px;margin-top:8px}
.ft{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
.ft th,.ft td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top;min-width:92px}
.ft th{font-size:12px;color:var(--fg)}
.ft td:first-child,.ft th:first-child{position:sticky;left:0;background:var(--card);color:var(--mut);font-weight:400;min-width:88px}
.ft tr.grp td{color:var(--mut);font-size:12px;background:var(--soft);font-weight:600}
.ft tr.grp td:first-child{background:var(--soft)}
.ft b{font-size:15px}
.ft.fs th,.ft.fs td{min-width:70px}.ft.fs td:first-child{color:var(--fg);min-width:96px}
.ai{margin-top:12px}.ai div{padding:8px 0;border-bottom:1px solid var(--line)}
.ai b{margin-right:6px}
.fn{color:var(--mut);font-size:12px;margin-top:10px}.fn a{color:var(--acc)}
.tk{margin:10px 0 0;padding-left:18px}.tk li{margin:4px 0}
footer{margin-top:14px;color:var(--mut);font-size:12px}
footer a{color:var(--acc)}
@media(max-width:760px){
 .stats,.idx{grid-template-columns:repeat(2,1fr)}
 .sec{grid-template-columns:minmax(0,1.3fr) 44px minmax(0,1fr) 44px;gap:4px 8px;font-size:13px}
 .dots{display:none}
 .sec .hd{white-space:nowrap;font-size:11px}
 .hint{display:block}
 .ftw{margin-top:4px}
 .ix .d{font-size:11px;gap:6px}
 .rows .hdr{display:none}
 .rows .row{grid-template-columns:1fr auto;gap:6px 8px;padding:10px 0}
 .nm{grid-column:1;grid-row:1/3}.px{grid-column:2;grid-row:1;font-size:15px;font-weight:600}
 .ms{display:grid;grid-column:1/-1;grid-row:3;grid-template-columns:repeat(4,1fr);gap:4px 8px}
 .m{text-align:left;font-size:13px}
 .m::before{content:attr(data-l);display:block;color:var(--mut);font-size:11px}
 .m50{display:block}.m50 .bar{margin-top:3px;min-width:0}
 .st{grid-column:2;grid-row:2}
}
"""

JS = """
const btns=document.querySelectorAll('[data-f]');
btns.forEach(b=>b.onclick=()=>{
  btns.forEach(x=>x.classList.toggle('on',x===b));
  const f=b.dataset.f;
  document.querySelectorAll('section.cat').forEach(s=>{
    let n=0;
    s.querySelectorAll('.row[data-t]').forEach(r=>{
      const ok=f==='all'||r.dataset[f]==='1';r.hidden=!ok;if(ok)n++;});
    s.hidden=!n;
  });
});
"""


def _ntm_fcf(fcf: list[dict], today: pd.Timestamp) -> float | None:
    """依距財年結束的月數，把前後兩個財年數值（FCF 或營收）加權成未來 12 個月"""
    for a, b in zip(fcf, fcf[1:]):
        end = pd.Timestamp(a["end"])
        if end > today:
            w = min((end - today).days / 365.0, 1.0)
            return a["m"] * w + b["m"] * (1 - w)
    return None


SALES_NOTES = {"ZS": "已宣布被 CrowdStrike 全股票收購，股價跟著換股比例走"}


def _usd_b(m: float) -> str:
    return f"{'-' if m < 0 else '+'}${abs(m) / 1000:,.2f}B"


def _fetch_sales(tickers: list[str]) -> dict[str, dict]:
    """從 Yahoo 抓營收預估、股數、現金、負債；失敗的沿用快取"""
    cache = json.loads(SALES_CACHE.read_text(encoding="utf-8")) if SALES_CACHE.exists() else {}
    for t in tickers:
        try:
            k = yf.Ticker(t)
            i, e = k.info, k.revenue_estimate
            end0 = pd.Timestamp(datetime.fromtimestamp(i["nextFiscalYearEnd"]).date())
            cache[t] = {
                "shares_m": (i.get("impliedSharesOutstanding") or i["sharesOutstanding"]) / 1e6,
                "cash_m": (i.get("totalCash") or 0) / 1e6, "debt_m": (i.get("totalDebt") or 0) / 1e6,
                "ttm_m": i["totalRevenue"] / 1e6,
                "r0": float(e.loc["0y", "avg"]) / 1e6, "r1": float(e.loc["+1y", "avg"]) / 1e6,
                "n": int(e.loc["+1y", "numberOfAnalysts"]),
                "end0": end0.strftime("%Y-%m-%d"),
                "asof": datetime.now().strftime("%Y-%m-%d"),
            }
        except Exception as x:  # noqa: BLE001
            print(f"EV/Sales 抓取失敗 {t}：{x}" + ("（沿用快取）" if t in cache else ""))
    OUT.mkdir(exist_ok=True)
    SALES_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache


def sales_sections(df: pd.DataFrame) -> dict[str, str]:
    """SALES_CATS 每個分類回傳一段 EV/Sales 可展開區塊"""
    esc = html.escape
    today = pd.Timestamp(datetime.now().date())
    subs = {c: df[df["category"] == c] for c in SALES_CATS if (df["category"] == c).any()}
    if not subs:
        return {}
    data = _fetch_sales([t for s in subs.values() for t in s["ticker"]])
    out = {}
    for cat, sub in subs.items():
        rows, asof = [], set()
        for _, r in sub.iterrows():
            d = data.get(r["ticker"])
            if not d:
                continue
            asof.add(d["asof"])
            mcap = r["close"] * d["shares_m"]
            ev = mcap + d["debt_m"] - d["cash_m"]
            w = min(max((pd.Timestamp(d["end0"]) - today).days / 365.0, 0.0), 1.0)
            ntm = d["r0"] * w + d["r1"] * (1 - w)
            g = (d["r1"] / d["r0"] - 1) * 100
            rows.append((ev / ntm, r, d, ev, g))
        if not rows:
            continue
        rows.sort(key=lambda x: x[0])
        h = [f"<details class='fund'><summary>展開估值：EV/Sales（{len(rows)} 家，由低到高）</summary>",
             "<div class='hint'>左右滑動看全部欄位</div><div class='ftw'><table class='ft fs'><tr>"
             "<th>公司</th><th>EV/NTM Sales</th><th>EV/TTM Sales</th><th>營收成長</th><th>EV/Sales÷成長×10</th>"
             "<th>營收預估</th><th>EV</th><th>淨現金</th><th>分析師數</th></tr>"]
        for m, r, d, ev, g in rows:
            h.append(
                f"<tr><td><b>{esc(r['name'])}</b><br><span class='mut'>{esc(r['ticker'])}"
                f"{'<br>' + esc(SALES_NOTES[r['ticker']]) if r['ticker'] in SALES_NOTES else ''}</span></td>"
                f"<td><b>{m:.1f}x</b></td><td>{ev / d['ttm_m']:.1f}x</td><td>{g:+.0f}%</td>"
                f"<td>{(f'{m / g * 10:.2f}' if g > 0 else '–')}</td>"
                f"<td>${d['r0'] / 1000:.2f}B → ${d['r1'] / 1000:.2f}B<br><span class='mut'>今年度結束 {d['end0'][:7]}</span></td>"
                f"<td>${ev / 1000:,.1f}B</td><td>{_usd_b(d['cash_m'] - d['debt_m'])}</td><td>{d['n']}</td></tr>")
        h.append(f"</table></div><p class='fn'>營收預估、股數、現金與負債來自 Yahoo Finance（抓取日 {esc('、'.join(sorted(asof)))}），"
                 "每次執行自動更新，抓不到時沿用上次的值。EV＝最新收盤×股數＋總負債（含租賃）－現金及短期投資；"
                 "股數含各類別股。NTM 是依財年結束日把今年度與下年度預估加權成未來 12 個月；營收成長＝下年度÷今年度。"
                 "各家財年不同，Cisco 等大型公司營收含硬體，倍數不宜直接與純軟體比較。僅數據整理，非投資建議。</p></details>")
        out[cat] = "".join(h)
    return out


def saas_section(df: pd.DataFrame) -> tuple[str, str]:
    """回傳 (所屬分類, 可展開區塊 HTML)；資料檔不存在時回傳空字串"""
    if not FUNDAMENTALS.exists():
        return "", ""
    f = json.loads(FUNDAMENTALS.read_text(encoding="utf-8"))
    esc = html.escape
    closes = df.set_index("ticker")["close"]
    today = pd.Timestamp(datetime.now().date())
    cos = {t: c for t, c in f["companies"].items() if t in closes.index}
    if not cos:
        return "", ""

    val: dict[str, dict] = {}
    for t, c in cos.items():
        mcap = closes[t] * c["shares_m"]
        ev = mcap - c["net_cash_m"]
        a, b = c["fcf"][0], c["fcf"][1]
        ntm = _ntm_fcf(c["fcf"], today)
        g = (b["m"] / a["m"] - 1) * 100
        val[t] = {
            "市值": f"${mcap / 1000:,.1f}B", "淨現金": f"${c['net_cash_m'] / 1000:,.2f}B", "EV": f"${ev / 1000:,.1f}B",
            "fy1": f"{ev / a['m']:.0f}x（{a['fy']}）", "fy2": f"{ev / b['m']:.0f}x（{b['fy']}）",
            "ntm": f"{ev / ntm:.0f}x" if ntm else "–",
            "g": f"{g:+.0f}%", "ng": f"{ev / ntm / g:.1f}" if ntm and g > 0 else "–",
            "fcf": f"${a['m'] / 1000:.2f}B → ${b['m'] / 1000:.2f}B",
        }
        ra, rb = c["rev"][0], c["rev"][1]
        rntm = _ntm_fcf(c["rev"], today)
        rg = (rb["m"] / ra["m"] - 1) * 100
        val[t].update({
            "evs": f"{ev / rntm:.1f}x" if rntm else "–",
            "rev": f"${ra['m'] / 1000:.2f}B → ${rb['m'] / 1000:.2f}B（{ra['fy']}→{rb['fy']}）",
            "rg": f"{rg:+.0f}%", "sg": f"{ev / rntm / rg * 10:.2f}" if rntm and rg > 0 else "–",
            "evarr": f"{ev / c['arr_m']:.1f}x",
            "arr": f"${c['arr_m'] / 1000:.2f}B<br><span class='mut'>{esc(c['arr_label'])}</span>",
        })

    def row(label: str, cells: list[str]) -> str:
        return f"<tr><td>{esc(label)}</td>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>"

    def grp(label: str) -> str:
        return f"<tr class='grp'><td colspan='{len(cos) + 1}'>{esc(label)}</td></tr>"

    h = ["<details class='fund'><summary>展開 SaaS 基本面：EV/Sales／EV/ARR／RPO／cRPO／Billings／NRR／NNARR／EV/FCF</summary>",
         "<div class='hint'>左右滑動看全部公司</div><div class='ftw'><table class='ft'><tr><th>指標</th>" +
         "".join(f"<th>{esc(c['name'])}<br><span class='mut'>{esc(t)}</span></th>" for t, c in cos.items()) + "</tr>",
         grp("估值：營收倍數（用最新收盤計算）"),
         row("EV/NTM Sales", [f"<b>{val[t]['evs']}</b>" for t in cos]),
         row("EV/ARR", [f"<b>{val[t]['evarr']}</b>" for t in cos]),
         row("ARR 基準", [val[t]["arr"] for t in cos]),
         row("營收預估", [val[t]["rev"] for t in cos]),
         row("營收成長", [val[t]["rg"] for t in cos]),
         row("EV/Sales÷營收成長×10", [val[t]["sg"] for t in cos]),
         grp("估值：自由現金流倍數"),
         row("EV/NTM FCF", [f"<b>{val[t]['ntm']}</b>" for t in cos]),
         row("EV/FCF 第 1 年", [val[t]["fy1"] for t in cos]),
         row("EV/FCF 第 2 年", [val[t]["fy2"] for t in cos]),
         row("FCF 預估", [val[t]["fcf"] for t in cos]),
         row("FCF 成長", [val[t]["g"] for t in cos]),
         row("EV/FCF÷FCF 成長", [val[t]["ng"] for t in cos]),
         grp("EV 組成"),
         row("EV", [val[t]["EV"] for t in cos]),
         row("市值", [val[t]["市值"] for t in cos]),
         row("淨現金", [val[t]["淨現金"] for t in cos]),
         grp("營運指標")]
    keys = list(next(iter(cos.values()))["metrics"])
    h += [row(k, [esc(c["metrics"].get(k, "–")) for c in cos.values()]) for k in keys]
    h.append(row("資料期別", [esc(c["period"]) for c in cos.values()]))
    h.append(row("下次財報", [esc(c["next_report"]) for c in cos.values()]))
    h.append("</table></div>")

    h.append("<h2 style='margin-top:16px'>AI 是新增營收，還是取代舊營收？</h2><div class='ai'>")
    for c in cos.values():
        h.append(f"<div><b>{esc(c['name'])}</b><span class='pill md'>{esc(c['ai_tag'])}</span><br>{esc(c['ai'])}</div>")
    h.append("</div><h2 style='margin-top:16px'>綜合評估</h2><ul class='tk'>" +
             "".join(f"<li>{esc(x)}</li>" for x in f["takeaway"]) + "</ul>")
    src = {c["fcf"][0]["src"]: 1 for c in cos.values()}
    links = "、".join(f"<a href='{esc(s['u'])}' rel='noopener'>{esc(s['t'])}</a>" for s in f["sources"])
    h.append(f"<p class='fn'>基本面更新 {esc(f['updated'])}。{esc(f['note'])}"
             f"營收預估來源：{esc(next(iter(cos.values()))['rev'][0]['src'])}。FCF 來源：{esc('、'.join(src))}。"
             f"NTM 是依財年結束日把前後兩年預估加權成未來 12 個月。EV/ARR：CrowdStrike 用公司揭露 ARR；Palo Alto 只有 NGS ARR，"
             f"不含傳統防火牆營收，倍數會偏高；Cloudflare、Palantir 未揭露 ARR，改用最近一季營收×4。各家財年不同，「第 1／2 年」不在同一時間，跨公司比較請看 NTM。"
             f"市值用基本股數，未計入員工選擇權等稀釋；Cloudflare 淨現金以可轉債帳面值計算。"
             f"僅數據整理，非投資建議。</p><p class='fn'>來源：{links}</p></details>")
    return f["category"], "".join(h)


def write_html(df: pd.DataFrame, summ: pd.DataFrame, alerts: list[str],
               failed: list[str], path: Path, young: list[str] | None = None) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    esc = html.escape
    stocks = df[df["category"] != "指數"]
    n_all, n50 = len(stocks), int(stocks["above50"].sum())
    n_ok = int((stocks["entry_ok"] == "✅").sum())
    n_hv = int((stocks["rating"] == "🔴重").sum())
    data_date = df["date"].max()

    parts = [f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>主題股均線追蹤</title><style>{CSS}</style></head><body><div class="wrap">
<header><h1>主題股均線追蹤</h1>
<div class="sub">資料日 {data_date}｜更新 {now}（台北）｜紅＝在均線上、綠＝在均線下</div>
<div class="nav"><a href="#taiex">台指年線反彈 ↓</a>　<a href="industry.html">美股行業地圖 →</a>　<a href="security.html">資安公司地圖 →</a></div></header>
<div class="stats">
<div class="stat"><span>站上 50MA</span><b>{n50}<small> / {n_all}</small></b></div>
<div class="stat"><span>符合條件</span><b class="acc">{n_ok}</b></div>
<div class="stat"><span>賣壓重</span><b>{n_hv}</b></div>
<div class="stat"><span>今日變化</span><b>{len(alerts)}</b></div>
</div>"""]

    idx = df[df["category"] == "指數"]
    if not idx.empty:
        parts.append('<div class="idx">')
        for _, r in idx.iterrows():
            parts.append(
                f"<div class='ix'><div class='t'>{esc(r['name'])}</div>"
                f"<div class='c'>{r['close']:,.2f}</div><div class='d'>"
                f"<span>距50 <b class='{_cls(r['vs50'])}'>{r['vs50']:+.1f}%</b></span>"
                f"<span>20日 <b class='{_cls(r['ret20'])}'>{r['ret20']:+.1f}%</b></span></div></div>")
        parts.append("</div>")

    rb = OUT / "taiex_rebound.json"
    if rb.exists():
        try:
            from taiex_rebound import to_html_card
            parts.append(to_html_card(json.loads(rb.read_text(encoding="utf-8"))))
        except Exception as ex:  # 卡片失敗不影響主頁
            print(f"台指反彈卡片略過：{ex}")

    if alerts:
        parts.append('<div class="card alert"><h2>今日變化</h2><ul>' +
                     "".join(f"<li>{esc(a)}</li>" for a in alerts) + "</ul></div>")

    cats = [c for c in WATCHLIST if c != "指數" and (df["category"] == c).any()]
    parts.append("<div class='card'><h2>類股強弱 <small>依平均距50MA排序</small></h2><div class='sec'>"
                 "<div class='hd'>分類</div><div class='hd right'>站上50</div>"
                 "<div class='hd'>平均距50MA</div><div class='hd right'>%</div>")
    for cat, r in summ.iterrows():
        k, n, avg = int(r["站上50MA"]), int(r["檔數"]), float(r["平均距50MA%"])
        dots = "".join(f"<i class='{'on' if i < k else ''}'></i>" for i in range(n))
        parts.append(
            f"<div><a href='#c{cats.index(cat)}'>{esc(cat)}</a></div>"
            f"<div class='kn'><span class='dots'>{dots}</span><span class='mut num'>{k}/{n}</span></div>"
            f"<div>{_bar(avg)}</div><div class='right num {_cls(avg)}'>{avg:+.1f}</div>")
    parts.append("</div></div>")

    parts.append("<nav class='chips'>"
                 "<button class='chip on' data-f='all'>全部</button>"
                 "<button class='chip' data-f='ok'>符合條件</button>"
                 "<button class='chip' data-f='up'>站上50</button>"
                 "<button class='chip' data-f='hv'>賣壓重</button><span class='chip sep'>|</span>" +
                 "".join(f"<a class='chip' href='#c{i}'>{esc(c)}</a>" for i, c in enumerate(cats)) +
                 "</nav>")

    fund_cat, fund_html = saas_section(df)
    sales_html = sales_sections(df)
    hdr = ("<div class='row hdr'><div>股票</div><div class='px'>收盤</div>"
           "<div class='m'>距20%</div><div class='m'>距50%</div><div class='m'>50MA</div>"
           "<div class='m'>距高%</div><div class='m'>20日%</div><div class='m'>RSI</div>"
           "<div class='m'>出貨</div><div class='m'>量比</div><div class='st'>狀態</div></div>")
    for i, cat in enumerate(cats):
        sub = df[df["category"] == cat]
        k = int(sub["above50"].sum())
        parts.append(f"<section class='cat card' id='c{i}'><h2>{esc(cat)} "
                     f"<small>站上50 {k}/{len(sub)}｜平均距50 {sub['vs50'].mean():+.1f}%</small></h2>"
                     f"<div class='rows'>{hdr}")
        for _, r in sub.iterrows():
            cls, label = RATING_PILL.get(r["rating"], ("lt", r["rating"]))
            ok = r["entry_ok"] == "✅"
            pills = (f"<span class='pill {cls}'>{label}</span>" +
                     ("<span class='pill ok'>符合條件</span>" if ok else ""))
            parts.append(
                f"<div class='row' data-t='1' data-ok='{int(ok)}' data-up='{int(r['above50'])}' "
                f"data-hv='{int(cls == 'hv')}'>"
                f"<div class='nm'><b>{esc(r['name'])}</b>"
                f"{'' if r['name'] == r['ticker'] else '<span>' + esc(r['ticker']) + '</span>'}</div>"
                f"<div class='px'>{r['close']:,.2f}</div><div class='ms'>"
                f"<div class='m {_cls(r['vs20'])}' data-l='距20MA'>{r['vs20']:+.1f}</div>"
                f"<div class='m m50' data-l='距50MA'><span class='v {_cls(r['vs50'])}'>{r['vs50']:+.1f}</span>{_bar(r['vs50'])}</div>"
                f"<div class='m' data-l='50MA'>{r['ma50_dir']}</div>"
                f"<div class='m' data-l='距高'>{r['dd_1y']:.0f}</div>"
                f"<div class='m {_cls(r['ret20'])}' data-l='20日'>{r['ret20']:+.1f}</div>"
                f"<div class='m' data-l='RSI'>{r['rsi']:.0f}</div>"
                f"<div class='m' data-l='出貨'>{int(r['dist_days'])}</div>"
                f"<div class='m' data-l='量比'>{_num(r['vol_ratio'], '{:.2f}')}</div></div>"
                f"<div class='st'>{pills}</div></div>")
        parts.append("</div>" + (fund_html if cat == fund_cat else "") + sales_html.get(cat, "") + "</section>")

    parts.append("""<details><summary>指標說明</summary><p>
距20%／距50%：收盤相對 20／50 日均線的距離。50MA：近 5 日均線方向。距高%：距一年高點。<br>
出貨：近 25 日收黑且量增的天數。量比：近 5 日均量 ÷ 前 50 日均量。<br>
賣壓輕＝站上 50MA；賣壓中＝跌破 50MA；賣壓重＝跌破 50MA 且 50MA 下彎、距一年高點跌逾 30%。<br>
符合條件＝站上 50MA 且 RSI14 &lt; 70，僅為篩選條件，非買賣建議。</p></details>""")
    if young:
        parts.append(f"<p class='mut'>上市未滿 70 個交易日，暫不計算均線：{esc('、'.join(young))}</p>")
    if failed:
        parts.append(f"<p class='mut'>抓取失敗：{esc(', '.join(failed))}</p>")
    parts.append("<footer>資料：Yahoo Finance｜<a href='latest.csv'>下載 CSV</a>｜"
                 "<a href='https://github.com/filcoabs-MUR/ma-tracker/blob/main/output/history.csv'>歷史紀錄</a>"
                 "｜僅數據整理，非投資建議</footer>")
    parts.append(f"</div><script>{JS}</script></body></html>")
    path.write_text("\n".join(parts), encoding="utf-8")

# ───────────────────────── 主程式 ─────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", action="store_true", help="跑完開啟 HTML")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    DAILY.mkdir(exist_ok=True)

    meta = [(cat, t, n) for cat, d in WATCHLIST.items() for t, n in d.items()]
    tickers = [t for _, t, _ in meta]
    print(f"抓取 {len(tickers)} 檔 ...")
    data = fetch_all(tickers)

    rows, failed, young = [], [], []
    for cat, t, n in meta:
        m = metrics(data[t]) if t in data else None
        if m is None:
            if t in data and len(data[t]) < 70:  # 新上市，資料天數不夠算均線
                young.append(f"{n}({t}) 上市 {len(data[t])} 日")
            else:
                failed.append(t)
            continue
        rows.append({"category": cat, "ticker": t, "name": n, **m})
    if not rows:
        print("全部抓取失敗，請檢查網路或 yfinance 版本")
        return 1

    df = build_table(pd.DataFrame(rows))
    summ = category_summary(df)

    today = datetime.now().strftime("%Y-%m-%d")
    latest_csv = OUT / "latest.csv"
    alerts = diff_alerts(df, latest_csv)

    df.to_csv(latest_csv, index=False, encoding="utf-8-sig")
    df.to_csv(DAILY / f"ma_{today}.csv", index=False, encoding="utf-8-sig")

    hist_path = OUT / "history.csv"
    h = df.assign(run_date=today)
    if hist_path.exists():
        h = pd.concat([pd.read_csv(hist_path), h], ignore_index=True)
    h.drop_duplicates(["run_date", "ticker"], keep="last").to_csv(
        hist_path, index=False, encoding="utf-8-sig")

    if alerts:
        (OUT / f"alerts_{today}.txt").write_text("\n".join(alerts), encoding="utf-8")

    html_path = OUT / "latest.html"
    write_html(df, summ, alerts, failed, html_path, young)

    # console
    pd.set_option("display.width", 200)
    pd.set_option("display.unicode.east_asian_width", True)
    print("\n== 類股強弱 ==")
    print(summ.to_string())
    print("\n== 站上50MA ==")
    print(df[df["above50"] & (df["category"] != "指數")][["name", "vs20", "vs50", "rsi", "entry_ok"]]
          .to_string(index=False))
    if alerts:
        print("\n== 今日變化 ==")
        print("\n".join(alerts))
    if young:
        print(f"\n上市未滿 70 日：{'、'.join(young)}")
    if failed:
        print(f"\n抓取失敗：{', '.join(failed)}")
    print(f"\nHTML：{html_path}")

    if args.open:
        webbrowser.open(html_path.as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
