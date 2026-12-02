#!/bin/bash
# ---------------------------------------------------------------------------
# Next-board probe for the task-list prefill kernel (kernels_prod9).
# PREPARED ONLY.  This script is never run in the offline round; it requires
# CONFIRM_BOARD=1 and is intentionally loud about every board-side write.
#
#   CONFIRM_BOARD=1 BOARD_IP=... BOARD_PW=... LOCKRUN=... \
#       tools/axera/inkling2/probe_prefill8.sh
#
# Stage 1 (time): GGML_AXERA_REPEAT_ROLE=prefill REPEAT_CALL=0 REPEAT_N=0.
#   The backend executes the real first prefill (one 8-token page), prints
#   "axera repeat: prefill call 0: first <ms> ms ..." and exits before the
#   mutated state is consumed.
# Stage 2 (hash): only if stage 1 passed.  GGML_AXERA_CALL_HASH=prefill,
#   --chunks 1, so exactly one prefill call runs and the backend prints the
#   pre/post hash of every IO.  A hang still leaves the "pre" lines visible.
#
# The prompt file has 22 Chinese tokens under the official tokenizer, so it
# passes llama-perplexity's tokens >= 2*n_ctx guard; --chunks 1 with -c 8 then
# evaluates exactly the first 8 tokens in one llama_decode, i.e. one 8-row
# prefill page.  The GGUF has add_bos_token=False and no BOS id, so no extra
# row/padding is inserted.  No zero/random input is ever submitted.
#
# Discipline:
#   * all NPU work goes through the board lock wrapper ($LOCKRUN) as a child of `inkling`;
#   * four core registers must be 0xF before and after;
#   * compare top_detail TIMEOUT/ERROR *count* with the pre-run snapshot;
#     any new line stops the round and the scene is copied to logs;
#   * one SIGTERM to the exact child PID only; no SIGKILL, no pkill;
#   * watchdog covers load (~180 s) + first call, not just the call.
# ---------------------------------------------------------------------------
set -u
if [ "${CONFIRM_BOARD:-0}" != "1" ]; then
    echo "probe_prefill8.sh: offline-prepared probe; set CONFIRM_BOARD=1 on the board round" >&2
    exit 0
fi

IP=${BOARD_IP:?set BOARD_IP to the board address}
SSH="sshpass -p ${BOARD_PW:?set BOARD_PW} ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=15 root@$IP"
SCP="sshpass -p ${BOARD_PW:?set BOARD_PW} scp -o StrictHostKeyChecking=no -o ConnectTimeout=10"
REGS="0x392002ac 0x3d2002ac 0x412002ac 0x452002ac"
H=${H:-/root/inkling}
KERNELS=${KERNELS:-$H/kernels_prod9}
BIN=${BIN:-$H/bin9}
GGUF=${GGUF:-$H/inkling2-mini-nvfp4.gguf}
LOCAL_PROMPT=$(cd "$(dirname "$0")" && pwd)/probe8.txt
PROMPT=$H/probe8.txt
WATCHDOG=${WATCHDOG:-300}
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=$H/logs/probe9_${STAMP}.log
TOP_SNAPSHOT=$H/logs/probe9_top_before_${STAMP}.txt

check() {
    local tag=$1 baseline=$2 out bad
    out=$($SSH "for a in $REGS; do printf '%s ' \$a; devmem \$a 32; done" 2>&1)
    echo "[cores $tag] $(echo "$out" | tr '\n' ' ')"
    if [ "$(echo "$out" | awk '{print $NF}' | grep -c '^0x0000000F$')" != "4" ]; then
        echo "probe_prefill8: core register not 0xF ($tag) - STOP, do not retry" >&2
        return 3
    fi
    bad=$($SSH "grep -cE 'TIMEOUT|ERROR' /proc/ax_proc/npu/top_detail 2>/dev/null || true")
    bad=${bad:-0}
    echo "[top_detail $tag] TIMEOUT/ERROR lines: $bad (baseline ${baseline:-n/a})"
    if [ -n "$baseline" ] && [ "$bad" -gt "$baseline" ]; then
        $SSH "cat /proc/ax_proc/npu/top_detail > $H/logs/probe9_top_after_${STAMP}.txt 2>/dev/null || true"
        echo "probe_prefill8: new TIMEOUT/ERROR ($tag) - STOP, scene copied" >&2
        return 3
    fi
    printf '%s\n' "$bad"
}

run_stage() {
    local mode=$1 envv=$2
    $SSH "cat > $H/job_probe9_${mode}.sh" <<EOF
#!/bin/sh
export LD_LIBRARY_PATH=/opt/lib GGML_AXERA_KERNEL_DIR=$KERNELS
export $envv
cd $H
$BIN/llama-perplexity -m $GGUF -lm none -ngl 99 -c 8 -b 8 -ub 8 --chunks 1 \\
    --no-warmup -t 4 -f $PROMPT > $H/logs/probe9_${mode}_${STAMP}.child.log 2>&1 &
pid=\$!
i=0
killed=0
while kill -0 \$pid 2>/dev/null; do
    i=\$((i + 1))
    if [ \$i -ge $WATCHDOG ]; then
        echo "job_probe9_${mode}: ${WATCHDOG} s watchdog -> SIGTERM exact pid \$pid" >&2
        kill -TERM \$pid
        killed=1
        # One SIGTERM only.  Give it 60 s to unwind; never SIGKILL.  If it is
        # still alive, record that fact and stop the round (exit 124).
        n=0
        while kill -0 \$pid 2>/dev/null && [ \$n -lt 60 ]; do
            sleep 1
            n=\$((n + 1))
        done
        if kill -0 \$pid 2>/dev/null; then
            echo "job_probe9_${mode}: child \$pid still alive 60 s after SIGTERM; STOP the round" >&2
            echo "job_probe9_${mode}: do not rerun; save /proc/ax_proc/npu/top_detail and dmesg" >&2
            exit 124
        fi
        break
    fi
    sleep 1
done
wait \$pid
rc=\$?
echo "job_probe9_${mode}: child rc=\$rc killed=\$killed"
exit \$rc
EOF
    $SSH "chmod +x $H/job_probe9_${mode}.sh"
    $SSH "${LOCKRUN:?set LOCKRUN to the board lock wrapper} inkling sh $H/job_probe9_${mode}.sh" 2>&1 | tee "$H/probe9_${mode}_${STAMP}.out"
    local rc=${PIPESTATUS[0]}
    $SSH "cp -f $H/probe9_${mode}_${STAMP}.out $H/logs/probe9_${mode}_${STAMP}.out 2>/dev/null || true"
    $SSH "cp -f $H/logs/probe9_${mode}_${STAMP}.child.log $H/logs/probe9_${mode}_${STAMP}.child.copy.log 2>/dev/null || true"
    echo "[$mode rc=$rc] board log: $H/logs/probe9_${mode}_${STAMP}.child.log"
    return $rc
}

$SSH "mkdir -p $H/logs"
$SCP "$LOCAL_PROMPT" "root@$IP:$PROMPT"
echo "[prompt] $LOCAL_PROMPT -> $PROMPT (8 real tokens, add_bos=false)"

OUT=$(check before "")
rc=$?
printf '%s\n' "$OUT"
[ $rc -eq 0 ] || exit 3
BASE_BAD=$(printf '%s\n' "$OUT" | tail -1)
[ -n "$BASE_BAD" ] || exit 3
$SSH "cat /proc/ax_proc/npu/top_detail > $TOP_SNAPSHOT 2>/dev/null || true"

run_stage time "GGML_AXERA_REPEAT_ROLE=prefill GGML_AXERA_REPEAT_CALL=0 GGML_AXERA_REPEAT_N=0"
rc=$?
if [ $rc -ne 0 ]; then
    echo "probe_prefill8: time stage rc=$rc; STOP (no hash retry in the same boot)" >&2
    check after "$BASE_BAD" >/dev/null || true
    exit $rc
fi
check after_time "$BASE_BAD" >/dev/null || exit 3

run_stage hash "GGML_AXERA_CALL_HASH=prefill"
rc=$?
check after_hash "$BASE_BAD" >/dev/null || exit 3
echo "probe_prefill8: DONE rc=$rc; copy $H/logs/probe9_*_${STAMP}.* back and record both stages"
exit $rc
