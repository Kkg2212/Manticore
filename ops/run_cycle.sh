#!/bin/sh
# One Manticore cycle (ingest, prep, fine-tune, gate, promote), as run nightly by launchd.
# Keeps the Mac awake while it works and writes a dated log to runs/logs/. Extra arguments
# go to `manticore cycle`, e.g. --skip-ingest or --set gate.sprt.max_games=200.
set -u
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 1
mkdir -p runs/logs
log="runs/logs/cycle-$(date +%Y%m%d-%H%M%S).log"

uv=""
for candidate in "$(command -v uv)" "$HOME/.local/bin/uv" /opt/homebrew/bin/uv /usr/local/bin/uv; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
        uv="$candidate"
        break
    fi
done
if [ -z "$uv" ]; then
    echo "run_cycle.sh: uv not found" >> "$log"
    exit 1
fi

echo "cycle started $(date)" >> "$log"
/usr/bin/caffeinate -i "$uv" run --quiet --project "$root" manticore cycle "$@" >> "$log" 2>&1
status=$?
echo "cycle finished $(date) with exit code $status" >> "$log"
exit $status
