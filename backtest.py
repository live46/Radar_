# -*- coding: utf-8 -*-
# بک‌تست خط فرمان (همان کار دکمهٔ «اجرای بک‌تست» صفحه) + آزمون حساسیت خروج.
#   python backtest.py [طول آزمون به کندل]        مثال: python backtest.py 60
#   python backtest.py --sweep [طول آزمون]        آزمون حساسیت خروج (فاز H)
import sys

import feeds
import radar
import strategy


def main():
    args = [a for a in sys.argv[1:]]
    sweep = "--sweep" in args
    nums = [int(a) for a in args if a.lstrip("-").isdigit()]
    lb = nums[0] if nums else 120
    radar.init()
    c = radar.db()
    s = radar.get_settings(c)
    if sweep:
        print("آزمون حساسیت خروج (یک فاکتور در هر بار، سیگنال‌ها مشترک) — بازهٔ %d کندل" % lb)
        out = strategy.sweep_exits(c, s, lookback=lb, progress=lambda m: print(".", m, flush=True))
        print()
        base = out["base"]
        print("پایه: فروش بخشی %.0f%% | دنبال‌کردن %s ATR | توقف زمانی %s کندل" % (
            base["partial_frac_pct"], base["trail_atr"], base["time_stop"]))
        for nm, v in out["runs"].items():
            if "error" in v:
                print("- %s: خطا (%s)" % (nm, v["error"]))
            elif v.get("n"):
                print("- %s: %d معامله، برد %.0f%%، میانگین %+.1f%%، سرمایه %+.0f%% (افت %.0f%%)، %d سیگنال" % (
                    nm, v["n"], v["win"] * 100, v["avg"] * 100, v["equity"] * 100, v["mdd"] * 100, v.get("signals") or 0))
            else:
                print("- %s: معامله‌ای بسته نشد (%d سیگنال)" % (nm, v.get("signals") or 0))
        print("\nنکته: پارامتری را فقط اگر نسبت به پایه در کل شبکه پایدار بهتر بود انتخاب کن؛ "
              "بهتر شدن در یک نقطه می‌تواند تصادفی باشد.")
        return
    res = strategy.run_backtest(c, s, {"lookback": lb, "use_ml": True}, lambda m: print(".", m))
    if "error" in res:
        print("خطا:", res["error"])
        return
    print()
    print(res["description"])
    print("\nمقایسه: خرید و نگه‌داری هم‌وزن %+.1f%% | صندوق %+.1f%%" % (res["buy_hold"] * 100, res["fund"] * 100))
    for nm, v in res["results"].items():
        if v.get("n"):
            print("- %s: %d معامله، برد %.0f%%، میانگین %+.1f%%، سرمایه %+.0f%% (افت %.0f%%)" % (
                nm, v["n"], v["win"] * 100, v["avg"] * 100, v["equity"] * 100, v["mdd"] * 100))
        else:
            print("- %s: معامله‌ای بسته نشد" % nm)


main()
