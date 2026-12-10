#!/usr/bin/env bash
# quant_perf: Q4 vs Q8 speed and memory on this machine. Run with NO other
# llama-server running (the P0 runs stop theirs): every number here assumes
# the GPU is otherwise idle.
#
#   quant_perf.sh bench   <outdir>   llama-bench pp512/tg128, CUDA and CPU, 5 reps
#   quant_perf.sh vram    <outdir>   peak VRAM at ctx 4k/8k/16k/32k, one ~80%-full prompt each
#   quant_perf.sh ppl     <outdir> <flores devtest dir>
#                                    PPL of Q8 and Q4 on FLORES eng_Latn / ben_Beng (same chunks),
#                                    and KL divergence of Q4 against Q8. Env: PPL_CHUNKS (20),
#                                    PPL_CTX (512), KLD_DIR (where the big Q8 logits file goes).
#
# QP_Q4 / QP_Q8 pick the env variants measured as "q4" / "q8" (default q4 / q8; the
# second checkpoint is QP_Q4=pq4 QP_Q8=pq8). Output files keep the q4/q8 labels.
#
# Results are JSON/CSV files in <outdir> (a Windows path under /mnt/c is fine).
set -euo pipefail
ENV_FILE="${TERMINUS_ENV:-$HOME/models/terminus.env}"
# shellcheck disable=SC1090
source "$ENV_FILE"
LLAMA="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
HERE="$(cd "$(dirname "$0")" && pwd)"
CMD="${1:?bench|vram|ppl}"; OUT="${2:?outdir}"
mkdir -p "$OUT"
VARIANTS=(q4 q8)
declare -A VAR_OF=([q4]="${QP_Q4:-q4}" [q8]="${QP_Q8:-q8}")

# Label (q4|q8) -> GGUF path of the variant chosen for it.
gguf_of() { local k="TERMINUS_${VAR_OF[$1]^^}_GGUF"; echo "${!k}"; }

meta() {
  { echo "{"
    echo "\"llama_cpp_commit\": \"$(git -C "$LLAMA" rev-parse HEAD)\","
    echo "\"gpu\": \"$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)\","
    echo "\"cpu\": \"$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)\","
    echo "\"variants\": {\"q4\": \"${VAR_OF[q4]}\", \"q8\": \"${VAR_OF[q8]}\"},"
    echo "\"nproc\": $(nproc), \"at\": \"$(date -u +%FT%TZ)\""
    echo "}"; } > "$OUT/meta_$CMD.json"
}

case "$CMD" in
  bench)
    meta
    for v in "${VARIANTS[@]}"; do
      g="$(gguf_of "$v")"
      "$LLAMA/build-cuda/bin/llama-bench" -m "$g" -ngl 999 -p 512 -n 128 -r 5 -o json > "$OUT/bench_cuda_$v.json"
      "$LLAMA/build/bin/llama-bench" -m "$g" -ngl 0 -t "$(nproc)" -p 512 -n 128 -r 3 -o json > "$OUT/bench_cpu_$v.json"
      echo "bench $v done" >&2
    done ;;
  vram)
    meta
    echo "variant,ctx,prompt_tokens,baseline_mib,peak_mib,delta_mib" > "$OUT/vram.csv"
    # Bodies go through files: a 100 KB prompt is past the per-argument limit.
    body_file="$OUT/.vram_body.json"
    sampler=""
    trap '[ -n "$sampler" ] && kill "$sampler" 2>/dev/null; pkill -f "llama-server.*--port 8091" || true' EXIT
    for v in "${VARIANTS[@]}"; do
      for ctx in 4096 8192 16384 32768; do
        pkill -f llama-server || true; sleep 2
        base="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)"
        samples="$OUT/.samples_${v}_${ctx}"
        ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; sleep 0.1; done ) > "$samples" &
        sampler=$!
        bash "$HERE/serve.sh" --variant "${VAR_OF[$v]}" --mode precise --ctx "$ctx" --port 8091 --no-verify > "$OUT/.server_${v}_${ctx}.log" 2>&1 &
        for _ in $(seq 1 120); do curl -sf http://127.0.0.1:8091/health >/dev/null && break; sleep 1; done
        # ~0.8 x ctx tokens of English filler (~4.3 chars/token), measured by the server itself.
        nchars=$(( ctx * 8 / 10 * 43 / 10 ))
        python3 - "$nchars" "$body_file" <<'PY'
import json, sys
n, out = int(sys.argv[1]), sys.argv[2]
text = ("The examination schedule for the semester is published on the notice board. " * 4000)[:n]
with open(out, "w") as fh:
    json.dump({"messages": [{"role": "user", "content": text + "\nSummarise in one line."}], "max_tokens": 16}, fh)
PY
        ptok="$(curl -s http://127.0.0.1:8091/v1/chat/completions -H 'Content-Type: application/json' -d @"$body_file" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("usage",{}).get("prompt_tokens",""))')"
        sleep 1; kill "$sampler"; sampler=""; pkill -f llama-server || true; sleep 2
        peak="$(sort -n "$samples" | tail -1)"
        echo "$v,$ctx,$ptok,$base,$peak,$((peak - base))" >> "$OUT/vram.csv"
        rm -f "$samples"
        echo "vram $v ctx=$ctx prompt=$ptok peak=$peak base=$base" >&2
      done
    done ;;
  ppl)
    # Q8 is the reference: its logits are saved, then Q4 is scored against them
    # (KL divergence, top-token agreement). Per language, same chunks for both.
    # The logits file is large (~n_vocab x 2 bytes per scored token): keep
    # KLD_DIR on a disk with room and PPL_CHUNKS small.
    meta
    FLORES="${3:?flores devtest dir}"
    KLD_DIR="${KLD_DIR:-$OUT/.kld}"; mkdir -p "$KLD_DIR"
    CHUNKS="${PPL_CHUNKS:-20}"; PCTX="${PPL_CTX:-512}"
    for lang in eng_Latn ben_Beng; do
      base="$KLD_DIR/q8_$lang.kld"
      "$LLAMA/build-cuda/bin/llama-perplexity" -m "$(gguf_of q8)" -ngl 999 -c "$PCTX" --chunks "$CHUNKS" \
        -f "$FLORES/$lang.devtest" --kl-divergence-base "$base" > "$OUT/ppl_q8_$lang.log" 2>&1
      "$LLAMA/build-cuda/bin/llama-perplexity" -m "$(gguf_of q4)" -ngl 999 -c "$PCTX" --chunks "$CHUNKS" \
        --kl-divergence-base "$base" --kl-divergence > "$OUT/kld_q4_vs_q8_$lang.log" 2>&1
      rm -f "$base"
      echo "ppl/kld $lang done" >&2
    done ;;
  *) echo "unknown command $CMD" >&2; exit 2 ;;
esac
