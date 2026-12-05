#!/usr/bin/env bash
# Launch llama-server for Terminus 1 in WSL2 (vendor runtime: llama.cpp b10829).
#
#   serve.sh --variant q4|q8|<name> --mode precise|reasoning [--ctx N] [--port 8080]
#            [--host 127.0.0.1] [--ngl 999] [--build build-cuda] [--no-verify] [--dry-run] [--kv q8_0]
#
# Model files are NEVER referenced from the repo. Paths and expected checksums come
# from an env file outside it (default ~/models/terminus.env), one block per variant:
#
#   TERMINUS_Q8_GGUF=/root/models/terminus1-q8/terminus1-q8_0.gguf
#   TERMINUS_Q8_TEMPLATE=/root/models/terminus1-q8/chat_template.jinja
#   TERMINUS_Q8_SHA256=<sha256 from the vendor guide>
#
# so a new build (e.g. the ternary one) is a new env block, not a code change.
#
# Modes follow the vendor setup guide:
#   precise    reasoning off, temp 0                       (coding, JSON, tools, precise answers)
#   reasoning  reasoning on, effort high, temp 0.3, top-p 0.95, top-k 0, repeat-penalty 1.05
# Sampling flags set server defaults; the eval client also sends them per request.
#
# Before exec'ing the server, a JSON launch manifest (commit, flags, file, checksum)
# is written to $TERMINUS_LOG_DIR so every run can name exactly what it measured.
set -euo pipefail

VARIANT="" MODE="" CTX="" PORT=8080 HOST=127.0.0.1 NGL=999 BUILD=build-cuda
VERIFY=1 DRY=0 KV=""
ENV_FILE="${TERMINUS_ENV:-$HOME/models/terminus.env}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant) VARIANT="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --ngl) NGL="$2"; shift 2 ;;
    --build) BUILD="$2"; shift 2 ;;
    --no-verify) VERIFY=0; shift ;;
    --kv) KV="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$VARIANT" && -n "$MODE" ]] || { echo "--variant and --mode are required" >&2; exit 2; }
[[ -f "$ENV_FILE" ]] || { echo "env file not found: $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"

KEY="$(echo "$VARIANT" | tr '[:lower:]-' '[:upper:]_')"
GGUF_VAR="TERMINUS_${KEY}_GGUF"; TPL_VAR="TERMINUS_${KEY}_TEMPLATE"; SHA_VAR="TERMINUS_${KEY}_SHA256"
GGUF="${!GGUF_VAR:-}"; TEMPLATE="${!TPL_VAR:-}"; EXPECTED_SHA="${!SHA_VAR:-}"
[[ -f "$GGUF" ]] || { echo "no GGUF for variant '$VARIANT' ($GGUF_VAR in $ENV_FILE)" >&2; exit 2; }
[[ -f "$TEMPLATE" ]] || { echo "no chat template for '$VARIANT' ($TPL_VAR)" >&2; exit 2; }

LLAMA_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
SERVER="$LLAMA_DIR/$BUILD/bin/llama-server"
[[ -x "$SERVER" ]] || { echo "llama-server not found: $SERVER" >&2; exit 2; }
COMMIT="$(git -C "$LLAMA_DIR" rev-parse HEAD)"
if [[ -n "${LLAMA_CPP_COMMIT:-}" && "$COMMIT" != "$LLAMA_CPP_COMMIT" ]]; then
  echo "llama.cpp is at $COMMIT, expected $LLAMA_CPP_COMMIT" >&2; exit 3
fi

case "$MODE" in
  precise)
    CTX="${CTX:-8192}"; NPRED=4096
    MODE_ARGS=(--reasoning off --temp 0 --top-p 0.95 --top-k 0 --repeat-penalty 1.0) ;;
  reasoning)
    CTX="${CTX:-32768}"; NPRED=8192
    MODE_ARGS=(--reasoning on --reasoning-effort high --temp 0.3 --top-p 0.95 --top-k 0 --repeat-penalty 1.05) ;;
  *) echo "mode must be precise or reasoning" >&2; exit 2 ;;
esac

ACTUAL_SHA="unverified"
if [[ $VERIFY -eq 1 ]]; then
  ACTUAL_SHA="$(sha256sum "$GGUF" | cut -c1-64)"
  if [[ -n "$EXPECTED_SHA" && "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
    echo "checksum mismatch for $GGUF: $ACTUAL_SHA != $EXPECTED_SHA" >&2; exit 4
  fi
fi
# Hashing reads the whole GGUF into page cache; on this host WSL memory is
# charged against a nearly full Windows commit limit, so give it back.
sync; echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true

ARGS=(-m "$GGUF" --alias "terminus1-${VARIANT}" --jinja --chat-template-file "$TEMPLATE"
      --reasoning-format deepseek
      -c "$CTX" -n "$NPRED" -ngl "$NGL" -np 1
      --host "$HOST" --port "$PORT" --metrics
      "${MODE_ARGS[@]}")
# Long-context runs only: a quantized KV cache (needs flash attention).
if [[ -n "$KV" ]]; then ARGS+=(-fa on -ctk "$KV" -ctv "$KV"); fi

LOG_DIR="${TERMINUS_LOG_DIR:-$HOME/terminus-logs}"
mkdir -p "$LOG_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MANIFEST="$LOG_DIR/launch_${VARIANT}_${MODE}_${PORT}_${STAMP}.json"
python3 - "$MANIFEST" "$VARIANT" "$MODE" "$GGUF" "$ACTUAL_SHA" "$EXPECTED_SHA" "$COMMIT" "$BUILD" "$SERVER" "${ARGS[@]}" <<'PY'
import json, os, sys
out, variant, mode, gguf, actual, expected, commit, build, server, *args = sys.argv[1:]
manifest = {
    "variant": variant, "mode": mode,
    "gguf_file": os.path.basename(gguf), "gguf_bytes": os.path.getsize(gguf),
    "sha256": actual, "sha256_expected": expected or None,
    "sha256_verified": actual != "unverified" and actual == expected,
    "llama_cpp_commit": commit, "build_dir": build, "server": server,
    "argv": args,
}
with open(out, "w") as fh:
    json.dump(manifest, fh, indent=2)
print(json.dumps(manifest))
PY

echo "manifest: $MANIFEST" >&2
[[ $DRY -eq 1 ]] && exit 0
exec "$SERVER" "${ARGS[@]}"
