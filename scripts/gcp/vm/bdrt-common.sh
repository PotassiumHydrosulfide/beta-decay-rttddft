# sourced by the bdrt-* scripts
set -u
[ -f /etc/bdrt/bdrt.env ] && set -a && . /etc/bdrt/bdrt.env && set +a
export PATH="/snap/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
FLAG="gs://${BUCKET}/control/run_enabled"
bdrt_event() {   # bdrt_event <name> [detail]  -> $RUNS_DIR/events.csv
  mkdir -p "$RUNS_DIR"
  echo "$(date -u +%Y-%m-%dT%H:%M:%S+00:00),$1,${2:-}" >> "$RUNS_DIR/events.csv"
}
