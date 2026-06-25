# Trading

## Get started (VPS or new machine)

> Requires Windows with MetaTrader5 installed and logged in.

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
pip install -r requirements.txt
```

Then run the backtest to confirm data loads:

```bash
python -m orb.run --config trailing_m30
```

---

## Live / paper monitor (dual M30 + H1)

```
python -m orb.live_monitor                  # DRY_RUN=True (default, safe)
python -m orb.live_monitor --dry-run false  # real orders — only when ready
```

## Backtest analysis

```
python -m orb.run --config trailing_m30
python -m orb.run --config trailing_h1
```

## Research

```
python research/trend_filter.py
python research/entry_confirm.py
python research/partial_close.py
python research/atr_buffer.py
python research/variable_risk.py
python research/multi_tf.py
python research/xauusd_orb.py
python research/ml_filter.py
python research/tsmom.py
```

## Diagnostics

```
python tools/check_server_offset.py
python tools/check_bar_density.py M30
python tools/check_bar_density.py H1
python tools/check_session_hour.py
```

## Adding a new variant

Edit `orb/configs.py` — add a dict with the flags you want, register it in `CONFIGS`.
All flag options are documented at the top of `build_setups()` in `orb/core.py`.
