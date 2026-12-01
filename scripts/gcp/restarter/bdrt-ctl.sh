#!/bin/bash
# Local control of the campaign VM (your machine, gcloud).
#   bdrt-ctl.sh enable   allow auto-restart (create gs://BUCKET/control/run_enabled)
#   bdrt-ctl.sh disable  stop auto-restart (VM keeps running until it stops)
#   bdrt-ctl.sh stop     disable + stop the VM now (worker checkpoints on SIGTERM)
#   bdrt-ctl.sh status   flag, VM status, last scheduler decisions, last VM events
set -euo pipefail
INSTANCE=${BDRT_INSTANCE:?set BDRT_INSTANCE=<vm-instance-name>}
ZONE=us-central1-b; REGION=us-central1; BUCKET=computation-project-bdrt
FLAG=gs://$BUCKET/control/run_enabled
case ${1:-status} in
  enable)  date -u +%FT%TZ | gcloud storage cp - $FLAG && echo "auto-restart enabled" ;;
  disable) gcloud storage rm -q $FLAG 2>/dev/null; echo "auto-restart disabled" ;;
  stop)    gcloud storage rm -q $FLAG 2>/dev/null || true
           gcloud compute instances stop $INSTANCE --zone=$ZONE ;;
  status)  gcloud storage ls $FLAG >/dev/null 2>&1 && echo "flag: ON" || echo "flag: off"
           gcloud compute instances describe $INSTANCE --zone=$ZONE --format='value(status)'
           gcloud functions logs read bdrt-restarter --gen2 --region=$REGION --limit=5 2>/dev/null | head -12 || true
           gcloud storage cat gs://$BUCKET/runs/events.csv 2>/dev/null | tail -8 || true ;;
  *) echo "usage: $0 {enable|disable|stop|status}"; exit 2 ;;
esac
