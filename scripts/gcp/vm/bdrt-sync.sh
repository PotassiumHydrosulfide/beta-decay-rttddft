#!/bin/bash
# Upload changed run files to gs://$BUCKET/runs/ (locks and temp files excluded).
. /opt/bdrt/bdrt-common.sh
exec 9>/tmp/bdrt-sync.lock
flock -w "${SYNC_LOCK_WAIT:-60}" 9 || exit 0
gcloud storage rsync -r -q --exclude='.*(\.tmp|/lock)$' "$RUNS_DIR" "gs://${BUCKET}/runs"
