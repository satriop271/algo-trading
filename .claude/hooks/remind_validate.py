"""PostToolUse hook: remind to run all 3 validation checks after configs.py is edited."""
import sys, json

data = json.load(sys.stdin)
path = data.get('tool_input', {}).get('file_path', '')

if 'configs.py' in path:
    print()
    print("[VALIDATE] configs.py changed — run all 3 checks before presenting results:")
    print("  python -m orb.run --config <name>")
    print("  Required: walk-forward (5 folds) + random baseline (>=75%) + concentration check")
