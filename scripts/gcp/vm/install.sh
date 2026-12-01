#!/bin/bash
# Install/refresh the bdrt systemd units on the VM.  Usage (repo root, on the VM):
#   sudo scripts/gcp/vm/install.sh            install + enable (worker starts at next boot)
#   sudo scripts/gcp/vm/install.sh --start    ... and start the worker now
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
install -d -m 755 /opt/bdrt /etc/bdrt
install -m 755 "$HERE"/bdrt-*.sh "$HERE"/bdrt-upload.py /opt/bdrt/
install -m 644 "$HERE"/*.service "$HERE"/*.timer /etc/systemd/system/
[ -f /etc/bdrt/bdrt.env ] || install -m 644 "$HERE/bdrt.env.example" /etc/bdrt/bdrt.env
rm -f /etc/systemd/system/bdrt-failed.service
systemctl daemon-reload
systemctl enable bdrt-shutdown-sync.service bdrt-sync.timer bdrt-worker.service
systemctl start bdrt-shutdown-sync.service bdrt-sync.timer
systemctl reset-failed bdrt-worker.service 2>/dev/null || true
if [ "${1:-}" = "--start" ]; then systemctl restart bdrt-worker.service; fi
systemctl --no-pager --lines=0 status bdrt-worker.service bdrt-shutdown-sync.service bdrt-sync.timer || true
