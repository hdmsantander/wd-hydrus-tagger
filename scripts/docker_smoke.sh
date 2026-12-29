#!/usr/bin/env bash
# Quick HTTP smoke for the wd-tagger Docker service (run on the host after compose up).
set -euo pipefail

TAGGER_URL="${TAGGER_URL:-http://127.0.0.1:8199}"

check() {
    local name="$1"
    local url="$2"
    if curl -sf --max-time 10 "$url" >/dev/null; then
        echo "OK  $name  $url"
    else
        echo "FAIL  $name  $url" >&2
        return 1
    fi
}

check "wd-tagger" "${TAGGER_URL}/api/app/status"
