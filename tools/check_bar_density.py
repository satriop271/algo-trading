"""
Check how many bars per trading day the broker provides, by year.
Usage: python tools/check_bar_density.py [M30|H1]
"""
import sys
import MetaTrader5 as mt5
import pandas as pd

SYMBOL = "USTEC"
TF_LABEL = sys.argv[1] if len(sys.argv) > 1 else "M30"
TF_MAP   = {"M30": (mt5.TIMEFRAME_M30, 16), "H1": (mt5.TIMEFRAME_H1, 8)}

if TF_LABEL not in TF_MAP:
    print(f"Unknown timeframe '{TF_LABEL}', use M30 or H1"); sys.exit(1)

mt5_tf, min_bars = TF_MAP[TF_LABEL]

if not mt5.initialize():
    print("Connection failed:", mt5.last_error()); quit()
if not mt5.symbol_select(SYMBOL, True):
    print("Could not select symbol:", mt5.last_error()); quit()

all_chunks, pos = [], 0
while True:
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5_tf, pos, 99000)
    if rates is None or len(rates) == 0: break
    all_chunks.append(pd.DataFrame(rates))
    if len(rates) < 99000: break
    pos += 99000
mt5.shutdown()

df = pd.concat(all_chunks, ignore_index=True)
df["time"] = pd.to_datetime(df["time"], unit="s")
df = df.drop_duplicates(subset="time").sort_values("time").set_index("time")
df["hour"] = df.index.hour
df["date"] = df.index.date
df["year"] = df.index.year

print(f"\n{SYMBOL} {TF_LABEL}: {len(df)} bars, {df.index.min()} to {df.index.max()}\n")
print("Bars per calendar day by year:")
for yr, ydf in df.groupby("year"):
    days = ydf.groupby("date").size()
    print(f"  {yr}: {len(days)} days, avg {days.mean():.1f} bars/day, min {days.min()}, max {days.max()}")

print(f"\nSession bars (hour>=14) needing >={min_bars} by year:")
session = df[df["hour"] >= 14]
for yr, ydf in session.groupby("year"):
    days = ydf.groupby("date").size()
    print(f"  {yr}: avg {days.mean():.1f}, days below {min_bars}: {(days < min_bars).sum()}/{len(days)}")
