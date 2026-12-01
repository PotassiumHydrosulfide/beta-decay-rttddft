#!/bin/bash
# Run on the COORDINATOR machine (needs git + OpenSSH): deploy the committed HEAD to a server and
# bootstrap it as a site.  Uncommitted changes are NOT deployed (git archive).
#
#   scripts/site/push_code.sh <ssh-dest> <remote-code-dir> --site-root <dir> --name <site> [bootstrap opts]
#
# Existing .venv on the server is kept; deleted files are not removed from the server.
set -euo pipefail
DEST=$1; RCODE=$2; shift 2
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
COMMIT=$(git -C "$REPO" rev-parse --short=12 HEAD)
echo "[push] $COMMIT -> $DEST:$RCODE"
git -C "$REPO" archive --format=tar.gz HEAD | \
  ssh -o BatchMode=yes "$DEST" "mkdir -p $RCODE && tar -xzf - -C $RCODE && echo $COMMIT > $RCODE/.deployed_commit"
ssh -o BatchMode=yes "$DEST" "bash $RCODE/scripts/site/bootstrap.sh $*"
