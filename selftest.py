# -*- coding: utf-8 -*-
# آزمون خودکار بدون اینترنت: python selftest.py   (باید در پایان «همه آزمون‌ها درست» بنویسد)
import copy
import math
import random
import sqlite3
from datetime import date, datetime, timedelta

import ml
import radar
import signals as sg


def candles(n=700, seed=3):
    rnd, d, c, out = random.Random(seed), date(2023, 1, 1), 1000.0, []
    for _ in range(n):
        while d.weekday() not in (5, 6, 0, 1, 2):
            d += timedelta(days=1)
        py = c
        ret = max(-0.03, min(0.03, rnd.gauss(0.0006, 0.018)))
        o, cl = py * (1 + rnd.gauss(0, 0.004)), py * (1 + ret)
        hi = min(max(o, cl) * (1 + abs(rnd.gauss(0, 0.006))), py * 1.03)
        lo = max(min(o, cl) * (1 - abs(rnd.gauss(0, 0.006))), py * 0.97)
        v = 1e7 * (1 + abs(rnd.gauss(0, 0.5)))
        out.append({"date": int(d.strftime("%Y%m%d")), "d": d.toordinal(), "o": o, "h": hi, "l": lo, "c": cl, "py": py,
                    "vol": v, "val": v * cl * 100, "n": 900})
        c, d = cl, d + timedelta(days=1)
    return out


def bars(spec, pys=None):
    out, py = [], 1000.0
    for k, (o, h, l, c) in enumerate(spec):
        out.append({"date": 20240101 + k, "d": 739000 + k, "o": o, "h": h, "l": l, "c": c, "py": (pys or {}).get(k, py),
                    "vol": 1e6, "val": 1e11, "n": 100})
        py = c
    return out


def test_no_lookahead():
    cd = candles()
    s = sg.S(cd)
    for i in range(210, 690, 23):
        a = (sg.features_at(s, i), [x["name"] for x in sg.setups_at(s, i)], sg.gate(s, i))
        fut = copy.deepcopy(cd[:i + 1])
        for k in range(5):
            x = dict(cd[i])
            x["c"] *= random.uniform(0.4, 2.5)
            x["h"], x["l"], x["o"] = x["c"] * 1.02, x["c"] * 0.98, x["c"]
            x["d"] += k + 1
            fut.append(x)
        s2 = sg.S(fut)
        b = (sg.features_at(s2, i), [x["name"] for x in sg.setups_at(s2, i)], sg.gate(s2, i))
        assert a == b, "نگاه به آینده در اندیس %d" % i


def test_simulator():
    plan = {"entry": 1000, "stop": 950, "t1": 1075, "t2": 1150, "risk_pct": 0.05, "atr": 20}
    cfg = dict(sg.CFG, slip=0, buy_fee=0, sell_fee=0)

    def run(spec, pys=None):
        return sg.simulate_trade(sg.S(bars(spec, pys)), 0, plan, cfg)
    assert run([(1000, 1001, 999, 1000), (1000, 1010, 940, 945)])["reason"] == "حد ضرر"
    r = run([(1000, 1001, 999, 1000), (1000, 1080, 1000, 1070), (1070, 1160, 1070, 1150)])
    assert r["reason"] == "هدف دوم" and abs(r["net"] - 0.12) < 1e-9
    assert run([(1000, 1001, 999, 1000), (930, 940, 925, 935)])["status"] == "nofill"
    assert run([(1000, 1001, 999, 1000), (1030, 1030, 1030, 1030)])["status"] == "nofill"
    assert run([(1000, 1001, 999, 1000), (1000, 1100, 940, 1050)])["reason"] == "حد ضرر"
    r = run([(1000, 1001, 999, 1000), (1000, 1000, 960, 940), (910, 910, 910, 910), (905, 910, 899, 905)], {2: 940.0, 3: 910.0})
    assert r["exit_i"] == 3


def test_ml_gate():
    rnd = random.Random(5)
    names = ["a", "b", "c"]

    def mk(n, signal):
        out = []
        for i in range(n):
            f = {k: rnd.gauss(0, 1) for k in names}
            z = (0.9 * f["a"] - 0.6 * f["b"]) if signal else 0.0
            y = 1 if rnd.random() < 1 / (1 + math.exp(-z)) else 0
            out.append({"d": 700000 + i // 4, "f": f, "y": y, "r": (0.04 if y else -0.03) + rnd.gauss(0, 0.01)})
        return out
    assert ml.walk_forward(mk(3000, True), names)[0]["ok"], "مدل باید الگوی واقعی را تأیید کند"
    bad = sum(ml.walk_forward(mk(2500, False), names)[0]["ok"] for _ in range(10))
    assert bad == 0, "مدل روی داده‌ی تصادفی نباید تأیید شود"
    assert not ml.walk_forward(mk(200, True), names)[0]["ok"]


def test_halftrend_golden():
    """تغییر روندهای HalfTrend باید با مرجع مستقل (ترجمهٔ Pine اصلی؛ با کد pandas جداگانه هم تطبیق داده شد) یکی باشد."""
    cd = candles(700, 3)
    ht = sg.halftrend_series([k["h"] for k in cd], [k["l"] for k in cd], [k["c"] for k in cd])
    tr = ht["trend"]
    flips = [i for i in range(1, len(tr)) if tr[i] != tr[i - 1]]
    assert flips[:14] == [41, 52, 65, 115, 137, 143, 174, 183, 201, 213, 218, 227, 239, 252], flips[:14]
    sig = [("B" if ht["buy"][i] else "S") for i in range(len(tr)) if ht["buy"][i] or ht["sell"][i]]
    assert all(a != b for a, b in zip(sig, sig[1:])), "خرید و فروش باید یکی‌درمیان باشند"


def test_missing_is_not_zero():
    comps = {"trend": 80.0, "volume": None, "flow": None, "setup": 85.0, "momentum": 100.0, "market": None, "macro": None}
    score, cov = sg.renormalize(comps)
    assert 80 < score < 95 and cov < 70
    assert sg.renormalize({k: None for k in sg.SCORE_W}) == (None, 0.0)


# ---------------- Ultimate: آزمون‌های بخش‌های جدید ----------------
def memdb():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    return c


def test_circuit_breaker():
    """⛔ قطع‌کنندهٔ مدار: زیان ماهانهٔ بیش از حد → ورود ممنوع؛ ماه بعد/سقف صفر → آزاد."""
    import engine
    c = memdb()
    c.execute("CREATE TABLE state(k TEXT PRIMARY KEY, v TEXT)")
    c.execute("""CREATE TABLE positions(id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, symbol TEXT, code TEXT,
        open_ts TEXT, open_price REAL, units REAL, qty REAL, due_ts TEXT, status TEXT, close_ts TEXT,
        close_price REAL, net REAL, fund REAL, src TEXT DEFAULT 'auto', est REAL)""")
    now = datetime.now()
    engine.sset(c, "total_capital", 100)
    c.execute("INSERT INTO positions(kind,symbol,units,net,status,close_ts) VALUES('stock','الف',50,-0.2,'closed',?)",
              (now.isoformat(timespec="seconds"),))
    tripped, pnl = engine.circuit_tripped(c, {"circuit_loss_pct": "5"}, now)
    assert tripped and pnl <= -10, "زیان ۱۰ واحدی از سقف ۵٪ باید مدار را قطع کند"
    assert not engine.circuit_tripped(c, {"circuit_loss_pct": "50"}, now)[0], "با سقف ۵۰٪ نباید قطع شود"
    assert not engine.circuit_tripped(c, {"circuit_loss_pct": "0"}, now)[0], "سقف صفر = خاموش"
    next_month = (now.replace(day=28) + timedelta(days=7)).replace(day=5)
    assert not engine.circuit_tripped(c, {"circuit_loss_pct": "5"}, next_month)[0], "ماه بعد خودکار ریست"
    # زیان ماه قبلی نباید ماه جدید را قطع کند
    old = now.replace(day=1) - timedelta(days=2)
    c.execute("INSERT INTO positions(kind,symbol,units,net,status,close_ts) VALUES('gold','gold',50,-0.3,'closed',?)",
              (old.isoformat(timespec="seconds"),))
    tripped2, _ = engine.circuit_tripped(c, {"circuit_loss_pct": "5"}, now)
    assert tripped2, "زیان همین ماه باید باقی بماند و مدار قطع باشد"


def test_open_new_allocation():
    """سهمیه سهام فقط باید بین همان picksای که واقعاً باز می‌شوند تقسیم شود (رفع باگ len(adv['picks']))."""
    import engine
    c = memdb()
    c.execute("CREATE TABLE stocks(ts TEXT, symbol TEXT, name TEXT, prev REAL, close REAL, last REAL,"
              " pmax REAL, pmin REAL, value REAL, trades REAL, up INTEGER, down INTEGER)")
    engine.init_tables(c)
    engine.sset(c, "fund_units", 100)
    engine.sset(c, "total_capital", 100)
    s = {"max_loss_pct": "10", "worst_gold_pct": "20", "worst_dollar_pct": "30", "worst_stock_pct": "30",
         "stock_count": "1", "horizon_days": "30", "circuit_loss_pct": "0",
         "stock_buy_fee_pct": "0.5", "stock_sell_fee_pct": "1"}
    picks = [{"symbol": "الف", "code": "1", "close": 1000.0}, {"symbol": "ب", "code": "2", "close": 2000.0},
             {"symbol": "ج", "code": "3", "close": 3000.0}]
    adv = {"gold": (False, "", None), "dollar": (False, "", None), "stocks": (True, "", 0.1),
           "picks": [(p, 0.1) for p in picks]}
    engine.open_new(c, s, datetime.now(), adv, [])
    rows = c.execute("SELECT * FROM positions WHERE kind='stock'").fetchall()
    assert len(rows) == 1 and rows[0]["symbol"] == "الف", "با stock_count=1 فقط یک سهم باز شود"
    # سهمیه کامل یک کلاس = ۱۰ واحد زیان / بدترین افت ۰٫۳ = ۳۳٫۳۳ واحد (نه تقسیم بر ۳)
    assert abs(rows[0]["units"] - 10 / 0.3) < 1e-6, "سهمیه باید بین picks منتخب تقسیم شود: %s" % rows[0]["units"]


def test_market_pulse():
    import engine
    rows = [{"prev": 100, "close": 103, "value": 2e11, "yval": 300}, {"prev": 100, "close": 99, "value": 1e11, "yval": 300},
            {"prev": 0, "close": 50, "value": 1e11, "yval": 300}, {"prev": 100, "close": 100.005, "value": 1e11, "yval": 300}]
    up, wavg, n = engine.market_pulse(rows)
    assert n == 3 and abs(up - 100 / 3) < 1e-6
    assert abs(wavg - (2 * 3 + 1 * (-1) + 1 * 0.005) / 4) < 1e-9
    assert engine.market_pulse([]) is None
    assert engine.market_pulse([{"prev": 0, "close": 5, "value": 1}]) is None


def test_universe_snapshot():
    """فاز D: فهرست روزانهٔ سهام برای کاهش سوگیری بقا باید ذخیره و نزولی‌مرتب شود."""
    c = memdb()
    rows = [{"lva": "الف", "lvc": "الف", "insCode": "1", "py": 100, "pcl": 101, "qtc": 5e10, "yVal": 300},
            {"lva": "ب", "lvc": "ب", "insCode": "2", "py": 100, "pcl": 99, "qtc": 9e10, "yVal": 300},
            {"lva": "ج", "lvc": "ج", "insCode": "3", "py": 0, "pcl": 50, "qtc": 1e12, "yVal": 300}]
    radar.save_universe_snapshot(c, rows, "2026-12-06T13:00:00")
    got = c.execute("SELECT symbol, value FROM universe_snapshots ORDER BY value DESC").fetchall()
    assert [r["symbol"] for r in got] == ["ب", "الف"], "سهم بدون prev معتبر نباید بیاید و مرتب‌سازی نزولی است"


def test_walk_forward_rolling():
    """آزمون غلتان: روی دادهٔ با سیگنال واقعی اکثریت پنجره‌ها تأیید، روی تصادفی خیر."""
    rnd = random.Random(9)
    names = ["a"]

    def mk(n, signal):
        out = []
        for i in range(n):
            f = {"a": rnd.gauss(0, 1)}
            z = 0.8 * f["a"] if signal else 0.0
            y = 1 if rnd.random() < 1 / (1 + math.exp(-z)) else 0
            out.append({"d": 700000 + i // 4, "f": f, "y": y, "r": (0.04 if y else -0.03) + rnd.gauss(0, 0.005)})
        return out
    rep = ml.walk_forward_rolling(mk(3000, True), names, min_train=400, min_test=100)[0]
    assert rep["ok"], rep
    bad = sum(ml.walk_forward_rolling(mk(2500, False), names, min_train=400, min_test=100)[0]["ok"] for _ in range(3))
    assert bad == 0, "دادهٔ تصادفی نباید در آزمون غلتان تأیید شود"
    short = ml.walk_forward_rolling(mk(100, True), names)[0]
    assert not short["ok"] and short["reasons"]


def test_cfg_exit_settings():
    """پارامترهای خروج باید از تنظیمات خوانده شوند (پایهٔ آزمون حساسیت)."""
    s = {"stock_buy_fee_pct": "0.5", "stock_sell_fee_pct": "1", "slippage_pct": "0.3", "price_limit_pct": "3",
         "min_avg_value_btoman": "10", "partial_frac_pct": "50", "trail_atr": "4", "time_stop": "7",
         "max_hold": "25", "ht_exit": "1"}
    cfg = sg.cfg_from_settings(s)
    assert abs(cfg["partial_frac"] - 0.5) < 1e-9 and abs(cfg["trail_atr"] - 4.0) < 1e-9
    assert cfg["time_stop"] == 7 and cfg["max_hold"] == 25 and cfg["ht_exit"] is True
    base = sg.cfg_from_settings({})
    assert base["partial_frac"] == sg.CFG["partial_frac"] and base["ht_exit"] is False


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("درست:", name)
    print("همه آزمون‌ها درست")
