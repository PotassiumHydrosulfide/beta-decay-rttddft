#!/bin/bash
# ExecStart of bdrt-shutdown-sync.service at boot: log the boot.
. /opt/bdrt/bdrt-common.sh
bdrt_event boot "$(curl -s -m 2 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/machine-type | sed 's#.*/##')"
exit 0
