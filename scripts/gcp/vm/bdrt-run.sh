#!/bin/bash
# ExecStart of bdrt-worker.service: run the campaign and map its exit code.
# The runner is started in the background and SIGTERM/SIGINT are forwarded to it, so that the
# worker slots can finish the current nuclear step and write a checkpoint before shutdown.
. /opt/bdrt/bdrt-common.sh
bdrt_event worker_start "$CAMPAIGN_DIR"
"$BDRT_HOME/.venv/bin/python" -m betadecay_rt.campaign run "$CAMPAIGN_DIR" \
    --slots "$SLOTS" --threads "$THREADS" --ckpt-wall "$CKPT_WALL_S" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null' TERM INT
wait "$pid"; rc=$?
while kill -0 "$pid" 2>/dev/null; do wait "$pid"; rc=$?; done   # wait again after a trapped signal
bdrt_event worker_exit "rc=$rc"
case $rc in
  0)  /opt/bdrt/bdrt-complete.sh; exit 0 ;;   # completed in this run
  10|11) exit 0 ;;                            # stopped by signal / already complete
  *)  exit "$rc" ;;                           # error -> systemd restarts (max 3 per 30 min)
esac
