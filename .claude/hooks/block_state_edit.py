"""PreToolUse hook: block Claude from editing live state files."""
import sys, json

data = json.load(sys.stdin)
path = data.get('tool_input', {}).get('file_path', '')

if 'orb_state_' in path:
    print(f"BLOCKED: {path} is a live state file. These must never be hand-edited — doing so corrupts the live monitor state.")
    sys.exit(1)
