"""Cloud Run function: restart the Spot VM after preemption, but only while gs://BUCKET/FLAG exists.

Called every 5 min by Cloud Scheduler (OIDC-authenticated POST). Environment variables:
PROJECT, ZONE, INSTANCE, BUCKET, FLAG (default control/run_enabled).
Every decision is logged as one JSON line (Cloud Logging, resource cloud_run_revision).
"""
import json
import os

import functions_framework
from google.cloud import compute_v1, storage

PROJECT, ZONE, INSTANCE = os.environ["PROJECT"], os.environ["ZONE"], os.environ["INSTANCE"]
BUCKET, FLAG = os.environ["BUCKET"], os.environ.get("FLAG", "control/run_enabled")


def _log(action, **kw):
    print(json.dumps({"severity": "WARNING" if action.endswith("failed") else "INFO",
                      "action": action, "instance": INSTANCE, **kw}), flush=True)


@functions_framework.http
def check_and_start(request):
    if not storage.Client(project=PROJECT).bucket(BUCKET).blob(FLAG).exists():
        _log("disabled")
        return ("disabled", 200)
    ic = compute_v1.InstancesClient()
    status = ic.get(project=PROJECT, zone=ZONE, instance=INSTANCE).status
    if status in ("TERMINATED", "STOPPED"):
        try:
            op = ic.start(project=PROJECT, zone=ZONE, instance=INSTANCE)
            op.result(timeout=90)            # raises on e.g. ZONE_RESOURCE_POOL_EXHAUSTED (Spot stock-out)
            _log("started", previous=status)
            return ("started", 200)
        except Exception as e:               # retried by the next scheduler tick; never 5xx
            _log("start_failed", previous=status, error=str(e)[:500])
            return ("start_failed", 200)
    _log("noop", status=status)
    return (status, 200)
