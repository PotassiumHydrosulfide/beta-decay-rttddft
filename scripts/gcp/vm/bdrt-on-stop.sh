#!/bin/bash
# ExecStop of bdrt-shutdown-sync.service: runs at shutdown AFTER the worker has stopped.
. /opt/bdrt/bdrt-common.sh
p=$(curl -s -m 2 -H "Metadata-Flavor: Google" \
    http://metadata.google.internal/computeMetadata/v1/instance/preempted 2>/dev/null || echo unknown)
bdrt_event shutdown "preempted=$p"
SYNC_LOCK_WAIT=2 timeout 12 /opt/bdrt/bdrt-sync.sh || bdrt_event shutdown_sync_incomplete ""
exit 0
