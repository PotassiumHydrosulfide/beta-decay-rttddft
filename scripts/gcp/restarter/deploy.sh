#!/bin/bash
# Deploy the Spot-VM auto-restarter. Self-contained: runs in Google Cloud Shell (or anywhere with
# gcloud and project-owner rights). Upload this one file to Cloud Shell and run:
#
#     bash deploy.sh [VM_NAME]
#
# VM_NAME may be omitted if the zone has exactly one VM. Optional environment overrides:
#     ZONE (us-central1-b)  BUCKET (computation-project-bdrt)  SCHEDULE ("*/5 * * * *")
#
# What it creates (idempotent; safe to re-run after a failure or to update the function):
#   * service account bdrt-restarter: custom role bdrtInstanceStarter (compute.instances.get/start)
#     bound on THIS VM only + read access to the bucket (control flag); also the scheduler identity
#   * service account bdrt-build: builds the function container (Cloud Build)
#   * Cloud Run function bdrt-restarter (gen2, python312) and Cloud Scheduler job bdrt-restarter
#   * ~/bdrt-ctl.sh  (enable | disable | stop | start | status) with the VM name filled in
# The function starts the VM only when it is TERMINATED/STOPPED AND gs://$BUCKET/control/run_enabled
# exists. The embedded sources are identical to main.py / requirements.txt / bdrt-ctl.sh in
# scripts/gcp/restarter (checked by tests/test_gcp_scripts.py).
set -euo pipefail
export CLOUDSDK_CORE_DISABLE_PROMPTS=1

ZONE=${ZONE:-us-central1-b}; REGION=${ZONE%-*}
BUCKET=${BUCKET:-computation-project-bdrt}
SCHEDULE=${SCHEDULE:-"*/5 * * * *"}
FN=bdrt-restarter; ROLE=bdrtInstanceStarter
step() { echo; echo "== [$1] $2"; }
die()  { echo "ERROR: $*" >&2; exit 1; }
retry() { local n=0; until "$@"; do n=$((n+1)); [ $n -ge 8 ] && return 1; echo "   (not ready yet, retry $n/7 in 10 s)"; sleep "${RETRY_SLEEP:-10}"; done; }
retry_deploy() { local n=0; until "$@"; do n=$((n+1)); [ $n -ge 3 ] && return 1; echo "   (deploy failed; new service accounts can take a minute to propagate - retry $n/2 in 60 s)"; sleep "${RETRY_SLEEP:-60}"; done; }

step 0 "preflight"
PROJECT=${GOOGLE_CLOUD_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}
[ -n "$PROJECT" ] || die "no project selected: run  gcloud config set project <PROJECT_ID>"
gcloud config set project "$PROJECT" >/dev/null 2>&1 || true
ACCOUNT=$(gcloud config get-value account 2>/dev/null || true)
INSTANCE=${1:-}
if [ -z "$INSTANCE" ]; then
  mapfile -t VMS < <(gcloud compute instances list --filter="zone:($ZONE)" --format='value(name)')
  [ "${#VMS[@]}" -eq 1 ] || die "give the VM name: bash deploy.sh <VM_NAME>   (VMs in $ZONE: ${VMS[*]:-none})"
  INSTANCE=${VMS[0]}
fi
gcloud compute instances describe "$INSTANCE" --zone="$ZONE" --format='value(name)' >/dev/null \
  || die "VM $INSTANCE not found in $ZONE"
PROV=$(gcloud compute instances describe "$INSTANCE" --zone="$ZONE" --format='value(scheduling.provisioningModel)')
gcloud storage ls "gs://$BUCKET" >/dev/null || die "bucket gs://$BUCKET not accessible"
SA=$FN@$PROJECT.iam.gserviceaccount.com
BSA=bdrt-build@$PROJECT.iam.gserviceaccount.com
echo "   project=$PROJECT  account=$ACCOUNT"
echo "   vm=$INSTANCE ($ZONE, ${PROV:-STANDARD})  bucket=gs://$BUCKET  schedule='$SCHEDULE'"

step 1 "enable APIs (first time: 1-2 min)"
gcloud services enable compute.googleapis.com cloudfunctions.googleapis.com run.googleapis.com \
  cloudbuild.googleapis.com artifactregistry.googleapis.com cloudscheduler.googleapis.com \
  iam.googleapis.com logging.googleapis.com storage.googleapis.com

step 2 "service accounts"
for s in "$FN:bdrt Spot VM restarter" "bdrt-build:bdrt function build"; do
  id=${s%%:*}
  gcloud iam service-accounts describe "$id@$PROJECT.iam.gserviceaccount.com" >/dev/null 2>&1 \
    || gcloud iam service-accounts create "$id" --display-name="${s#*:}"
done
retry gcloud iam service-accounts describe "$SA" --format='value(email)' >/dev/null
retry gcloud iam service-accounts describe "$BSA" --format='value(email)' >/dev/null

step 3 "least-privilege role on the VM, read access to the bucket"
PERMS=compute.instances.get,compute.instances.start
if gcloud iam roles describe "$ROLE" --project="$PROJECT" >/dev/null 2>&1; then
  if [ "$(gcloud iam roles describe "$ROLE" --project="$PROJECT" --format='value(deleted)')" = "True" ]; then
    gcloud iam roles undelete "$ROLE" --project="$PROJECT" >/dev/null
  fi
  gcloud iam roles update "$ROLE" --project="$PROJECT" --permissions="$PERMS" >/dev/null
else
  gcloud iam roles create "$ROLE" --project="$PROJECT" --title="bdrt instance starter" \
    --permissions="$PERMS" --stage=GA >/dev/null
fi
retry gcloud compute instances add-iam-policy-binding "$INSTANCE" --zone="$ZONE" \
  --member="serviceAccount:$SA" --role="projects/$PROJECT/roles/$ROLE" >/dev/null
retry gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member="serviceAccount:$SA" --role=roles/storage.objectViewer >/dev/null
for r in roles/cloudbuild.builds.builder roles/logging.logWriter roles/artifactregistry.writer; do
  retry gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$BSA" --role="$r" \
    --condition=None >/dev/null
done
echo "   ok"

step 4 "function source"
SRC=$HOME/bdrt-restarter-src; rm -rf "$SRC"; mkdir -p "$SRC"
cat > "$SRC/main.py" <<'__MAIN_PY__'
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
__MAIN_PY__
cat > "$SRC/requirements.txt" <<'__REQUIREMENTS__'
functions-framework==3.*
google-cloud-compute>=1.19
google-cloud-storage>=2.18
__REQUIREMENTS__
python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$SRC/main.py"
echo "   $SRC"

step 5 "deploy Cloud Run function (build: 2-4 min)"
retry_deploy gcloud functions deploy "$FN" --gen2 --region="$REGION" --runtime=python312 \
  --source="$SRC" --entry-point=check_and_start --trigger-http --no-allow-unauthenticated \
  --service-account="$SA" --build-service-account="projects/$PROJECT/serviceAccounts/$BSA" \
  --memory=256Mi --timeout=120s --max-instances=1 \
  --set-env-vars="PROJECT=$PROJECT,ZONE=$ZONE,INSTANCE=$INSTANCE,BUCKET=$BUCKET"
URL=$(gcloud functions describe "$FN" --gen2 --region="$REGION" --format='value(serviceConfig.uri)')
retry gcloud functions add-invoker-policy-binding "$FN" --region="$REGION" --member="serviceAccount:$SA" >/dev/null
echo "   $URL"

step 6 "Cloud Scheduler job"
if gcloud scheduler jobs describe "$FN" --location="$REGION" >/dev/null 2>&1; then
  gcloud scheduler jobs update http "$FN" --location="$REGION" --schedule="$SCHEDULE" --uri="$URL" \
    --http-method=POST --oidc-service-account-email="$SA" --oidc-token-audience="$URL" \
    --attempt-deadline=150s >/dev/null
else
  gcloud scheduler jobs create http "$FN" --location="$REGION" --schedule="$SCHEDULE" --uri="$URL" \
    --http-method=POST --oidc-service-account-email="$SA" --oidc-token-audience="$URL" \
    --attempt-deadline=150s --time-zone=UTC >/dev/null
fi
echo "   ok"

step 7 "control script ~/bdrt-ctl.sh"
cat > "$HOME/bdrt-ctl.sh" <<'__BDRT_CTL__'
#!/bin/bash
# Control of the campaign VM from Cloud Shell or any machine with gcloud.
#   bdrt-ctl.sh enable   allow auto-restart (create gs://BUCKET/control/run_enabled)
#   bdrt-ctl.sh disable  stop auto-restart (the VM keeps running until it stops)
#   bdrt-ctl.sh stop     disable + stop the VM now (the worker checkpoints on SIGTERM)
#   bdrt-ctl.sh start    start the VM once (does not enable auto-restart)
#   bdrt-ctl.sh status   flag, VM status, last restarter decisions, last VM events
# deploy.sh installs this as ~/bdrt-ctl.sh with the VM name filled in; BDRT_INSTANCE overrides it.
set -euo pipefail
INSTANCE=${BDRT_INSTANCE:-__INSTANCE__}
ZONE=${BDRT_ZONE:-__ZONE__}; BUCKET=${BDRT_BUCKET:-__BUCKET__}
case "$INSTANCE$ZONE$BUCKET" in *__*) echo "set BDRT_INSTANCE, BDRT_ZONE and BDRT_BUCKET (or install via deploy.sh)"; exit 2 ;; esac
FLAG=gs://$BUCKET/control/run_enabled
case ${1:-status} in
  enable)  date -u +%FT%TZ | gcloud storage cp -q - "$FLAG" && echo "auto-restart enabled" ;;
  disable) gcloud storage rm -q "$FLAG" 2>/dev/null || true; echo "auto-restart disabled" ;;
  stop)    gcloud storage rm -q "$FLAG" 2>/dev/null || true
           gcloud compute instances stop "$INSTANCE" --zone="$ZONE" ;;
  start)   gcloud compute instances start "$INSTANCE" --zone="$ZONE" ;;
  status)  if gcloud storage ls "$FLAG" >/dev/null 2>&1; then echo "flag:   ON  (auto-restart enabled)"; else echo "flag:   off"; fi
           echo "vm:     $(gcloud compute instances describe "$INSTANCE" --zone="$ZONE" --format='value(status)')"
           echo "restarter (last 5):"
           gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="bdrt-restarter" AND jsonPayload.action:*' \
             --freshness=1d --limit=5 --format='value(timestamp,jsonPayload.action,jsonPayload.status,jsonPayload.previous,jsonPayload.error)' 2>/dev/null | sed 's/^/  /' || true
           echo "vm events (last 8):"
           gcloud storage cat "gs://$BUCKET/runs/events.csv" 2>/dev/null | tail -8 | sed 's/^/  /' || true ;;
  *) echo "usage: $0 {enable|disable|stop|start|status}"; exit 2 ;;
esac
__BDRT_CTL__
sed -i -e "s#__INSTANCE__#$INSTANCE#" -e "s#__ZONE__#$ZONE#" -e "s#__BUCKET__#$BUCKET#" "$HOME/bdrt-ctl.sh"
chmod +x "$HOME/bdrt-ctl.sh"
echo "   ok"

step 8 "smoke test: trigger the scheduler once and read the function's decision"
gcloud scheduler jobs run "$FN" --location="$REGION"
LOGQ='resource.type="cloud_run_revision" AND resource.labels.service_name="'$FN'" AND jsonPayload.action:*'
got=""
for i in $(seq 1 12); do
  sleep "${RETRY_SLEEP:-10}"
  got=$(gcloud logging read "$LOGQ" --freshness=5m --limit=1 \
        --format='value(timestamp,jsonPayload.action,jsonPayload.status,jsonPayload.error)' 2>/dev/null || true)
  [ -n "$got" ] && break
done
echo "   last decision: ${got:-<no log yet - check again with ~/bdrt-ctl.sh status in a minute>}"

cat <<EOF

Done. The restarter checks every 5 min; it starts $INSTANCE only while the flag exists.
  ~/bdrt-ctl.sh status     flag, VM status, recent decisions and VM events
  ~/bdrt-ctl.sh enable     turn auto-restart ON  (before/while a campaign runs)
  ~/bdrt-ctl.sh stop       turn it OFF and stop the VM (always stop the VM this way)
EOF
