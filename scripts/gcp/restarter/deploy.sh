#!/bin/bash
# One-time deployment of the Spot-VM restarter (run on YOUR machine with gcloud, project owner).
#   ./deploy.sh <vm-instance-name>
# Creates: service accounts bdrt-restarter (runtime + scheduler caller) and bdrt-build (Cloud Build),
# a custom role allowing only instances.get/start (bound on this one VM), read access to the
# control flag in the bucket, the Cloud Run function and a 5-minute Cloud Scheduler job.
set -euo pipefail
INSTANCE=${1:?usage: deploy.sh <vm-instance-name>}
PROJECT=$(gcloud config get-value project 2>/dev/null)
REGION=us-central1; ZONE=us-central1-b; BUCKET=computation-project-bdrt
SA=bdrt-restarter@$PROJECT.iam.gserviceaccount.com
BSA=bdrt-build@$PROJECT.iam.gserviceaccount.com
HERE=$(cd "$(dirname "$0")" && pwd)

gcloud services enable compute.googleapis.com cloudfunctions.googleapis.com run.googleapis.com \
  cloudbuild.googleapis.com artifactregistry.googleapis.com cloudscheduler.googleapis.com \
  iam.googleapis.com logging.googleapis.com

gcloud iam service-accounts describe $SA >/dev/null 2>&1 || \
  gcloud iam service-accounts create bdrt-restarter --display-name="bdrt Spot VM restarter"
gcloud iam service-accounts describe $BSA >/dev/null 2>&1 || \
  gcloud iam service-accounts create bdrt-build --display-name="bdrt function build"

# least privilege: get/start this VM only
gcloud iam roles describe bdrtInstanceStarter --project=$PROJECT >/dev/null 2>&1 || \
  gcloud iam roles create bdrtInstanceStarter --project=$PROJECT --title="bdrt instance starter" \
    --permissions=compute.instances.get,compute.instances.start --stage=GA
gcloud compute instances add-iam-policy-binding $INSTANCE --zone=$ZONE \
  --member=serviceAccount:$SA --role=projects/$PROJECT/roles/bdrtInstanceStarter
gcloud storage buckets add-iam-policy-binding gs://$BUCKET \
  --member=serviceAccount:$SA --role=roles/storage.objectViewer
# build service account for the function's container build
for r in roles/cloudbuild.builds.builder roles/logging.logWriter roles/artifactregistry.writer; do
  gcloud projects add-iam-policy-binding $PROJECT --member=serviceAccount:$BSA --role=$r --condition=None >/dev/null
done

gcloud functions deploy bdrt-restarter --gen2 --region=$REGION --runtime=python312 \
  --source="$HERE" --entry-point=check_and_start --trigger-http --no-allow-unauthenticated \
  --service-account=$SA --build-service-account=projects/$PROJECT/serviceAccounts/$BSA \
  --memory=256Mi --timeout=120s --max-instances=1 \
  --set-env-vars=PROJECT=$PROJECT,ZONE=$ZONE,INSTANCE=$INSTANCE,BUCKET=$BUCKET
URL=$(gcloud functions describe bdrt-restarter --gen2 --region=$REGION --format='value(serviceConfig.uri)')
gcloud functions add-invoker-policy-binding bdrt-restarter --region=$REGION --member=serviceAccount:$SA

if gcloud scheduler jobs describe bdrt-restarter --location=$REGION >/dev/null 2>&1; then
  gcloud scheduler jobs update http bdrt-restarter --location=$REGION --schedule="*/5 * * * *" \
    --uri="$URL" --http-method=POST --oidc-service-account-email=$SA --oidc-token-audience="$URL"
else
  gcloud scheduler jobs create http bdrt-restarter --location=$REGION --schedule="*/5 * * * *" \
    --uri="$URL" --http-method=POST --oidc-service-account-email=$SA --oidc-token-audience="$URL" \
    --attempt-deadline=150s
fi
echo "deployed: $URL"
echo "test now:  gcloud scheduler jobs run bdrt-restarter --location=$REGION"
echo "logs:      gcloud functions logs read bdrt-restarter --gen2 --region=$REGION --limit=20"
