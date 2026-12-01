#!/bin/bash
# Control of the campaign VM from Cloud Shell or any machine with gcloud.
#   bdrt-ctl.sh enable   allow auto-restart (create gs://BUCKET/control/run_enabled)
#   bdrt-ctl.sh disable  stop auto-restart (the VM keeps running until it stops)
#   bdrt-ctl.sh stop     disable + stop the VM now (the worker checkpoints on SIGTERM)
#   bdrt-ctl.sh start    start the VM once (does not enable auto-restart)
#   bdrt-ctl.sh status   flag, VM status, last restarter decisions, last VM events
# deploy.sh installs this as ~/bdrt-ctl.sh with the VM name filled in; BDRT_INSTANCE overrides it.
set -euo pipefail
INSTANCE=${BDRT_INSTANCE:-__INSTANCE__}
ZONE=${BDRT_ZONE:-__ZONE__}; BUCKET=${BDRT_BUCKET:-__BUCKET__}
case "$INSTANCE$ZONE$BUCKET" in *__*) echo "set BDRT_INSTANCE, BDRT_ZONE and BDRT_BUCKET (or install via deploy.sh)"; exit 2 ;; esac
FLAG=gs://$BUCKET/control/run_enabled
case ${1:-status} in
  enable)  date -u +%FT%TZ | gcloud storage cp -q - "$FLAG" && echo "auto-restart enabled" ;;
  disable) gcloud storage rm -q "$FLAG" 2>/dev/null || true; echo "auto-restart disabled" ;;
  stop)    gcloud storage rm -q "$FLAG" 2>/dev/null || true
           gcloud compute instances stop "$INSTANCE" --zone="$ZONE" ;;
  start)   gcloud compute instances start "$INSTANCE" --zone="$ZONE" ;;
  status)  if gcloud storage ls "$FLAG" >/dev/null 2>&1; then echo "flag:   ON  (auto-restart enabled)"; else echo "flag:   off"; fi
           echo "vm:     $(gcloud compute instances describe "$INSTANCE" --zone="$ZONE" --format='value(status)')"
           echo "restarter (last 5):"
           gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="bdrt-restarter" AND jsonPayload.action:*' \
             --freshness=1d --limit=5 --format='value(timestamp,jsonPayload.action,jsonPayload.status,jsonPayload.previous,jsonPayload.error)' 2>/dev/null | sed 's/^/  /' || true
           echo "vm events (last 8):"
           gcloud storage cat "gs://$BUCKET/runs/events.csv" 2>/dev/null | tail -8 | sed 's/^/  /' || true ;;
  *) echo "usage: $0 {enable|disable|stop|start|status}"; exit 2 ;;
esac
