#!/usr/bin/env bash
# Uses a backend running on a machine only reachable through ssh: forwards its port to this machine, and serves the
# client here, on http://localhost (which browsers allow to use the microphone).
#
#   scripts/tunnel.sh SERVER        SERVER as given to ssh: a host, user@host, or a Host of ~/.ssh/config
#
# Environment variables, all optional:
#   BACKEND_PORT=5001   port of the backend on SERVER (it may listen on 127.0.0.1 only there)
#   LOCAL_PORT=5001     port of the backend here: the client's default backend URL is http://localhost:5001
#   CLIENT_PORT=8080    port of the client here
#
# Needs ssh, curl and python3 (only to serve the client's static files).
set -euo pipefail

SERVER="${1:?usage: $0 SERVER}"
BACKEND_PORT="${BACKEND_PORT:-5001}"
LOCAL_PORT="${LOCAL_PORT:-5001}"
CLIENT_PORT="${CLIENT_PORT:-8080}"
CLIENT_DIR="$(cd "$(dirname "$0")/../client" && pwd)"
CONTROL="$(mktemp -d)/ssh-control"

# -f: ssh goes to the background once connected, after any password or passphrase prompt
ssh -f -N -M -S "$CONTROL" -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
    -L "127.0.0.1:$LOCAL_PORT:127.0.0.1:$BACKEND_PORT" "$SERVER"
trap 'ssh -S "$CONTROL" -O exit "$SERVER" 2>/dev/null; rm -rf "$(dirname "$CONTROL")"' EXIT
trap 'exit 130' INT TERM  # so that Ctrl+C or a kill also closes the tunnel

if ! curl -fs --retry 5 --retry-connrefused --retry-delay 1 "http://127.0.0.1:$LOCAL_PORT/api/v1/" >/dev/null; then
    echo "The tunnel is open, but no backend answers on port $BACKEND_PORT of $SERVER" >&2
    exit 1
fi

echo "Backend of $SERVER: http://localhost:$LOCAL_PORT"
[ "$LOCAL_PORT" = 5001 ] || echo "Set the client's Backend URL to http://localhost:$LOCAL_PORT"
echo "Client: http://localhost:$CLIENT_PORT/ (Ctrl+C to stop)"
echo "If the backend restricts VOICEDESIGNER_CORS_ORIGINS, it must allow http://localhost:$CLIENT_PORT"
python3 -m http.server "$CLIENT_PORT" --bind 127.0.0.1 --directory "$CLIENT_DIR"
