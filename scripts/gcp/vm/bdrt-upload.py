#!/usr/bin/python3
"""Upload run files changed since the last full sync to gs://$BUCKET/runs/ (shutdown path).

Uses only the system Python stdlib and the VM metadata-server access token, so it works during
shutdown, when the snap-packaged gcloud can no longer start (its scope lives in the user's systemd
manager, which is stopped early). Priority: events.csv files, checkpoints/markers, then obs.h5.
Usage: bdrt-upload.py [time_budget_s]   (env: RUNS_DIR, BUCKET)
"""
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

RUNS, BUCKET = os.environ["RUNS_DIR"], os.environ["BUCKET"]
EXCLUDE = re.compile(r"(\.tmp|/lock|/\.crash_count|/\.last_sync)$")
MD = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"


def changed_files(since):
    out = []
    for d, _, fs in os.walk(RUNS):
        for f in fs:
            p = os.path.join(d, f)
            if EXCLUDE.search(p):
                continue
            try:
                m = os.path.getmtime(p)
            except FileNotFoundError:
                continue
            if m >= since:
                out.append(p)
    # events.csv first, obs.h5 last
    return sorted(out, key=lambda p: (not p.endswith("events.csv"), p.endswith("obs.h5"), p))


def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    t0 = time.monotonic()
    marker = os.path.join(RUNS, ".last_sync")
    files = changed_files(os.path.getmtime(marker) - 1 if os.path.exists(marker) else 0)
    req = urllib.request.Request(MD, headers={"Metadata-Flavor": "Google"})
    token = json.load(urllib.request.urlopen(req, timeout=3))["access_token"]
    ok = 0
    for p in files:
        left = budget - (time.monotonic() - t0)
        if left <= 0.5:
            break
        name = urllib.parse.quote("runs/" + os.path.relpath(p, RUNS), safe="")
        url = f"https://storage.googleapis.com/upload/storage/v1/b/{BUCKET}/o?uploadType=media&name={name}"
        with open(p, "rb") as fh:
            data = fh.read()
        r = urllib.request.Request(url, data=data, method="POST", headers={
            "Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream"})
        try:
            urllib.request.urlopen(r, timeout=left).read()
            ok += 1
        except Exception as e:                     # keep going; the next boot's sync catches up
            print(f"upload failed: {p}: {e}", file=sys.stderr)
    print(f"uploaded {ok}/{len(files)} in {time.monotonic() - t0:.1f} s")
    return 0 if ok == len(files) else 1


if __name__ == "__main__":
    sys.exit(main())
