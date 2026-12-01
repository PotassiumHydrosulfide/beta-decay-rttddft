#!/bin/bash
# Campaign finished: final upload, disable auto-restart, optionally power off.
. /opt/bdrt/bdrt-common.sh
bdrt_event campaign_complete "$CAMPAIGN_DIR"
/opt/bdrt/bdrt-sync.sh
gcloud storage rm -q "$FLAG" 2>/dev/null && bdrt_event flag_cleared complete
/opt/bdrt/bdrt-sync.sh
[ "${POWEROFF_ON_COMPLETE:-1}" = 1 ] && sudo -n systemctl poweroff
exit 0
