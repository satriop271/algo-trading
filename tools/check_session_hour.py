"""Print average tick volume by broker hour to identify the session open."""
import MetaTrader5 as mt5
import pandas as pd

SYMBOL = "USTEC"

if not mt5.initialize():
    print("Connection failed:", mt5.last_error()); quit()
if not mt5.symbol_select(SYMBOL, True):
    print("Could not select symbol:", mt5.last_error()); quit()

rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1, 0, 99000)
mt5.shutdown()

df = pd.DataFrame(rates)
df["time"] = pd.to_datetime(df["time"], unit="s")
df = df.set_index("time")
df = df.rename(columns={"tick_volume": "volume"})
avg = df.groupby(df.index.hour)["volume"].mean().sort_index()

print(f"\nAvg tick volume by broker hour ({SYMBOL} H1):")
for h, v in avg.items():
    bar    = "#" * int(v / avg.max() * 50)
    marker = "  <-- highest" if v == avg.max() else ""
    print(f"  {h:2d}:00  {v:8.1f}  {bar}{marker}")

print(f"\nMedian: {avg.median():.1f}  |  Hour-0 volume: {avg.get(0,0):.1f} ({avg.get(0,0)/avg.median():.1f}x median)")
