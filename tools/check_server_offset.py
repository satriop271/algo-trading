"""Check broker server clock vs your machine's real UTC time."""
import MetaTrader5 as mt5
from datetime import datetime, timezone

if not mt5.initialize():
    print("Connection failed:", mt5.last_error()); quit()
if not mt5.symbol_select("EURUSD", True):
    print("Could not select EURUSD:", mt5.last_error()); mt5.shutdown(); quit()

real_utc = datetime.now(timezone.utc).replace(tzinfo=None)
print(f"Your machine UTC:  {real_utc.strftime('%Y-%m-%d %H:%M:%S')}")

rates = mt5.copy_rates_from_pos("EURUSD", mt5.TIMEFRAME_M1, 1, 1)
mt5.shutdown()
if rates is None or len(rates) == 0:
    print("Could not get recent M1 bar."); quit()

bar_time = datetime.utcfromtimestamp(int(rates[0]["time"]))
print(f"Last closed M1 bar: {bar_time.strftime('%Y-%m-%d %H:%M:%S')} (broker time)")
diff = (real_utc - bar_time).total_seconds() / 60
print(f"\nGap: {diff:.1f} minutes")
print("~1-3 min = broker matches UTC (normal lag).  Multiple of 60 = real tz offset.")
