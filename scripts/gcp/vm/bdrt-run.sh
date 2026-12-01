#!/bin/bash
# ExecStart of bdrt-worker.service: run the campaign and map its exit code.
# The runner is started in the background and SIGTERM/SIGINT are forwarded to it, so that the
# worker slots can finish the current nuclear step and write a checkpoint before shutdown.
# Crash-loop guard: only consecutive ERROR exits are counted (manual starts/stops and preemptions
# reset the counter); at MAX_CRASHES the failure handler clears the auto-restart flag.
. /opt/bdrt/bdrt-common.sh
CRASHES="$RUNS_DIR/.crash_count"; MAX_CRASHES=${MAX_CRASHES:-3}
bdrt_event worker_start "$CAMPAIGN_DIR"
"$BDRT_HOME/.venv/bin/python" -m betadecay_rt.campaign run "$CAMPAIGN_DIR" \
    --slots "$SLOTS" --threads "$THREADS" --ckpt-wall "$CKPT_WALL_S" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null' TERM INT
wait "$pid"; rc=$?
while kill -0 "$pid" 2>/dev/null; do wait "$pid"; rc=$?; done   # wait again after a trapped signal
bdrt_event worker_exit "rc=$rc"
case $rc in
  0)     echo 0 > "$CRASHES"; /opt/bdrt/bdrt-complete.sh; exit 0 ;;   # completed in this run
  10|11) echo 0 > "$CRASHES"; exit 0 ;;                            # stopped by signal / already complete
esac
n=$(( $(cat "$CRASHES" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$CRASHES"
if [ "$n" -ge "$MAX_CRASHES" ]; then
  echo 0 > "$CRASHES"
  /opt/bdrt/bdrt-failed.sh          # clears the flag, optionally powers off
  exit 0                            # do not let systemd restart it again
fi
exit "$rc"                          # systemd restarts after RestartSec
