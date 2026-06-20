#!/usr/bin/env bash
# Sync the working tree to the server and run a command there.
# Code syncs up; top-level data/ (golden .mat files) and .git stay server-side and local-side respectively.
# Note: only the top-level data/ is excluded (anchored with a leading slash), so tutorial/data/ does sync.
# Usage: scripts/remote-run.sh "<command to run in the remote repo dir>"
set -euo pipefail
HOST="${PFNET_HOST:-asai-12-abhijith}"
REMOTE_DIR="${PFNET_REMOTE_DIR:-pfnet-octave-port}"
VENV="${PFNET_VENV:-pfnet-venv}"
LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"
rsync -az --delete --exclude '.git/' --exclude '/data/' "$LOCAL_DIR/" "$HOST:$REMOTE_DIR/"
ssh "$HOST" "cd '$REMOTE_DIR' && [ -f \"\$HOME/$VENV/bin/activate\" ] && source \"\$HOME/$VENV/bin/activate\" || true; $*"
