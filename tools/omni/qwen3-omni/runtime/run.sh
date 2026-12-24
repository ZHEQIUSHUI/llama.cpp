#!/bin/sh
# AX8860P Qwen3-Omni. Run with sh from any directory.
set -eu
ulimit -c 0
export MTMD_OMNI_AUDIO_FAST="${MTMD_OMNI_AUDIO_FAST:-1}"
export MTMD_AUDIO_THREADS="${MTMD_AUDIO_THREADS:-8}"
export MTMD_OMNI_IMAGE_FAST="${MTMD_OMNI_IMAGE_FAST:-exact}"
H=$(CDPATH='' cd -P "$(dirname "$0")" && pwd)
usage() {
    cat <<'HELP'
sh run.sh 'The capital of France is' [N]          raw completion
sh run.sh -f p1k.txt [N]                          raw prompt file
sh run.sh --ask 'What is the capital of France?' [N]
sh run.sh -c                                      interactive text chat
sh run.sh -i bus.jpg 'Describe the image.' [N]
sh run.sh -a speech.mp3 'Transcribe the audio.' [N]
sh run.sh -i bus.jpg -a speech.mp3 'Describe both.' [N]
sh run.sh --speech -a speech30.wav 'Summarize this.' 128  text + WAV
sh run.sh --speech --help                         speech input and output options
sh run.sh -s [PORT]                               local OpenAI-compatible API (NP=1..16, CTX=4096..32768)
sh bench.sh                                       benchmark and raw logs
For text, N is the maximum new tokens (default 512). Context CTX supports 4096..32768 (multiple of 256).
HELP
}
die() { printf '%s\n' "$*" >&2; exit 2; }
number() {
    case "$1" in ''|0*|*[!0-9]*) die "Expected positive integer for $2" ;; esac
    [ "${#1}" -le 5 ] && [ "$1" -le "$3" ] || die "$2 exceeds $3"
}
readable() { [ -f "$1" ] && [ -r "$1" ] || die "Cannot read $1"; }
case ${1:-} in -h|--help) usage; exit 0 ;; '') usage >&2; exit 2 ;; esac
if [ "$1" = --speech ]; then
    shift
    exec sh "$H/run_speech.sh" "$@"
fi
G=${GGUF:-$H/Qwen3-Omni-30B-A3B-NVFP4.gguf}
MM=${MMPROJ:-$H/mmproj-Qwen3-Omni-30B-A3B-BF16.gguf}
np=${NP:-1}
number "$np" NP 16
if [ "${1:-}" = -s ] && [ -z "${CTX:-}" ] && [ "$np" -gt 1 ]; then
    C=$((4096 * np))
    [ "$C" -le 32768 ] || C=32768
else
    C=${CTX:-4096}
fi
number "$C" CTX 32768
[ "$C" -ge 4096 ] && [ "$((C % 256))" -eq 0 ] || die 'CTX must be a multiple of 256 between 4096 and 32768'
ic=${IMAGE_CTX:-4096}
number "$ic" IMAGE_CTX 32768
[ "$ic" -ge 4096 ] || die 'IMAGE_CTX must be between 4096 and 32768'
max_n=$((C - 1))
pixels=${IMAGE_MAX_TOKENS:-384}
number "$pixels" IMAGE_MAX_TOKENS 384
threads=${THREADS:-8}
number "$threads" THREADS 128
export LD_LIBRARY_PATH="$H/bin:/opt/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_AXERA_KERNEL_DIR="${GGML_AXERA_KERNEL_DIR:-$H/kernels}"
export GGML_AXERA_SYNC="${GGML_AXERA_SYNC:-1}"
export LLAMA_MTMD_MEDIA_IN_BATCH=1 LLAMA_MTMD_EMBED_CACHE_MIB=0 LLAMA_MTMD_IMAGE_CACHE=0
device=${OMNI_DEVICE:-AXERA}
case $device in
    AXERA) ngl=99; readable "$GGML_AXERA_KERNEL_DIR/manifest.json" ;;
    none) ngl=0 ;; # explicit CPU validation with the host tool build
    *) die 'Unknown OMNI_DEVICE' ;;
esac
exe=llama-completion
mode=$1
case $mode in
    -s)
        [ "$#" -le 2 ] || die 'Usage: sh run.sh -s [PORT]'
        port=${2:-8080}
        number "$port" PORT 65535
        readable "$MM"
        exe=llama-server
        set -- --mmproj "$MM" --mmproj-device "$device" --image-max-tokens "$pixels" \
            --jinja --chat-template-file "$H/chat_template.jinja" --reasoning off \
            -np "$np" -ctxcp 0 --cache-ram 0 --no-context-shift --no-ui \
            --host "${HOST:-127.0.0.1}" --port "$port" --alias Qwen3-Omni
        if [ "$np" -gt 1 ]; then
            export LLAMA_PREFILL_ROUND_ROBIN="${LLAMA_PREFILL_ROUND_ROBIN:-0}"
            kv_pages=$(( (C + 255) / 256 + 1 ))
            [ "$kv_pages" -le 128 ] || kv_pages=128
            per_slot=$(( ((kv_pages - 1) / np) * 256 ))
            [ "$per_slot" -ge 256 ] || die 'CTX too small for requested NP'
            set -- "$@" --kv-unified --kv-unified-per-slot "$per_slot"
        fi
        if [ -n "${MEDIA_PATH:-}" ]; then
            set -- "$@" --media-path "$MEDIA_PATH"
        fi
        ;;
    -c)
        [ "$#" = 1 ] || die 'Usage: sh run.sh -c'
        set -- -cnv --jinja --chat-template-file "$H/chat_template.jinja" --no-context-shift
        ;;
    -i|-a)
        exe=llama-mtmd-cli
        readable "$MM"
        image='' audio=''
        while [ "${1:-}" = -i ] || [ "${1:-}" = -a ]; do
            [ "$#" -ge 3 ] || die 'A media path and a question are required'
            readable "$2"
            case "$2" in *,*) die 'Media paths must not contain commas' ;; esac
            case $1 in
                -i) [ -z "$image" ] || die 'Use one image'; image=$2 ;;
                -a) [ -z "$audio" ] || die 'Use one audio file'; audio=$2 ;;
            esac
            shift 2
        done
        [ "$#" -le 2 ] && [ -n "$1" ] || die 'Expected a question and optional N'
        n=${2:-512}
        number "$n" N "$max_n"
        set -- --mmproj "$MM" --mmproj-device "$device" --image-max-tokens "$pixels" \
            --jinja --chat-template "$(cat "$H/chat_template.jinja")" -p "$1" -n "$n"
        if [ "$mode" = -i ] && [ -n "$audio" ]; then
            set -- "$@" --image "$image" --audio "$audio"
        else
            if [ -n "$audio" ]; then set -- "$@" --audio "$audio"; fi
            if [ -n "$image" ]; then set -- "$@" --image "$image"; fi
        fi
        ;;
    *)
        case $mode in
            --ask|-f|--) shift ;;
            -*) die 'Unknown option. Try sh run.sh --help' ;;
        esac
        [ "$#" -ge 1 ] && [ "$#" -le 2 ] && [ -n "$1" ] || die 'Expected a prompt and optional N'
        n=${2:-512}
        number "$n" N "$max_n"
        case $mode in
            -f) readable "$1"; set -- -no-cnv -f "$1" ;;
            --ask) set -- -cnv --single-turn --jinja --chat-template-file "$H/chat_template.jinja" -p "$1" ;;
            *) set -- -no-cnv -p "$1" ;;
        esac
        set -- "$@" -n "$n" --no-display-prompt --no-context-shift
        ;;
esac
readable "$G"
program=$H/bin/$exe
readable "$program"
[ -x "$program" ] || chmod u+x "$program"
exec "$program" -m "$G" --device "$device" -ngl "$ngl" -c "$C" -b 4096 -ub 4096 \
    --fit off -t "$threads" --temp 0 --no-escape --perf "$@"
