#!/bin/bash
# Upload changed run files to gs://$BUCKET/runs/ (locks and temp files excluded).
# On success the marker $RUNS_DIR/.last_sync (time of the sync START) tells the shutdown uploader
# which files changed since.
. /opt/bdrt/bdrt-common.sh
exec 9>/tmp/bdrt-sync.lock
flock -w "${SYNC_LOCK_WAIT:-60}" 9 || exit 0
mkdir -p "$RUNS_DIR"; start=$(date +%s)
gcloud storage rsync -r -q --exclude='.*(\.tmp|/lock|/\.crash_count|/\.last_sync)$' "$RUNS_DIR" "gs://${BUCKET}/runs" \
  && touch -d "@$start" "$RUNS_DIR/.last_sync"
