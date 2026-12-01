#!/bin/bash
# ExecStop of bdrt-shutdown-sync.service: runs at shutdown AFTER the worker has stopped.
# Uses bdrt-upload.py (stdlib + metadata token), not the gcloud snap, which cannot start this late.
. /opt/bdrt/bdrt-common.sh
p=$(curl -s -m 2 -H "Metadata-Flavor: Google" \
    http://metadata.google.internal/computeMetadata/v1/instance/preempted 2>/dev/null || echo unknown)
bdrt_event shutdown "preempted=$p"
if msg=$(timeout 12 /usr/bin/python3 /opt/bdrt/bdrt-upload.py 10 2>&1); then
  bdrt_event shutdown_upload "${msg##*$'\n'}"
else
  bdrt_event shutdown_upload_incomplete "$(echo "$msg" | tail -1 | cut -c1-120)"
fi
exit 0
