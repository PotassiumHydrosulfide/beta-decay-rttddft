#!/bin/bash
# Called by bdrt-run.sh after MAX_CRASHES consecutive error exits (crash loop): stop auto-restart so the VM is not restarted forever.
. /opt/bdrt/bdrt-common.sh
bdrt_event worker_crashloop "$CAMPAIGN_DIR"
gcloud storage rm -q "$FLAG" 2>/dev/null && bdrt_event flag_cleared crashloop
/opt/bdrt/bdrt-sync.sh
[ "${POWEROFF_ON_FAILURE:-1}" = 1 ] && sudo -n systemctl poweroff
exit 0
