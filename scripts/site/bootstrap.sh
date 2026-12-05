#!/bin/bash
# Prepare a generic Linux server (Ubuntu/Debian, x86_64 or aarch64) as a campaign site.
# Runs ON THE SERVER, from an unpacked project checkout (see push_code.sh, or the coordinator's
# Claude Science deployment). Idempotent: re-run after every code update.
#
#   bash scripts/site/bootstrap.sh --site-root ~/bdrt-site --name lab-x86 [--skip-tests] [--no-apt]
#
# Steps: (1) check OS/arch, (2) apt build tools if missing and passwordless sudo exists,
# (3) uv (pinned version) into ~/.local/bin, (4) pin Python 3.14 and `uv sync --frozen`,
# (5) Phase 0 + campaign + multi-site tests and the cross-site twin check, (6) siteagent init.
# The last stdout line is BDRT-JSON:{...} with the outcome (read by the coordinator).
set -euo pipefail
UV_VERSION=${UV_VERSION:-0.13.7}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SITE_ROOT=""; NAME=""; TESTS=1; APT=1
while [ $# -gt 0 ]; do
  case $1 in
    --site-root) SITE_ROOT=$2; shift 2 ;;
    --name) NAME=$2; shift 2 ;;
    --skip-tests) TESTS=0; shift ;;
    --no-apt) APT=0; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[ -n "$SITE_ROOT" ] || { echo "--site-root is required" >&2; exit 2; }
SITE_ROOT=${SITE_ROOT/#\~/$HOME}
log() { echo "[bootstrap] $*"; }

# (1) platform
ARCH=$(uname -m)
case $ARCH in x86_64|aarch64) ;; *) echo "unsupported arch $ARCH" >&2; exit 3 ;; esac
# read os-release in a subshell: it defines NAME, which would clobber --name
OS_PRETTY=$( . /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-unknown}" )
log "host $(hostname) arch $ARCH os $OS_PRETTY cpus $(nproc)"

# (2) build tools (only needed for sdist-only extras; core deps are binary wheels)
if [ $APT = 1 ] && ! command -v cc >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    log "installing build-essential git curl"
    sudo -n apt-get update -qq && sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential git curl >/dev/null
  else
    log "no compiler and no passwordless sudo/apt: continuing (binary wheels only)"
  fi
fi

# (3) uv
export PATH=$HOME/.local/bin:$PATH
if ! command -v uv >/dev/null 2>&1 || [ "$(uv --version | awk '{print $2}')" != "$UV_VERSION" ]; then
  log "installing uv $UV_VERSION"
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_NO_MODIFY_PATH=1 sh >/dev/null
  else
    wget -qO- "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_NO_MODIFY_PATH=1 sh >/dev/null
  fi
fi
log "$(uv --version)"

# (4) environment
cd "$CODE"
export UV_NO_CONFIG=1          # ignore stray uv.toml/pyproject above CODE; it also ignores .python-version,
[ -f .python-version ] || echo 3.14 > .python-version    # so the pin is passed explicitly below
PYVER=$(cat .python-version)
if [ -x .venv/bin/python ] && ! .venv/bin/python -c "import sys; sys.exit(not sys.version.startswith('$PYVER'))"; then
  log "removing .venv built for $(.venv/bin/python -V 2>&1) (want $PYVER)"; rm -rf .venv
fi
if ! uv sync --frozen --group dev --python "$PYVER" > uv-sync.log 2>&1; then
  tail -40 uv-sync.log; echo "BDRT-JSON:{\"ok\":false,\"error\":\"uv sync failed\"}"; exit 4
fi
tail -1 uv-sync.log
PY=$CODE/.venv/bin/python

# (5) tests + twin check
TEST_RC=skipped; TWIN=null
if [ $TESTS = 1 ]; then
  export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
  if "$PY" -m pytest -q -p no:cacheprovider tests/test_phase0.py tests/test_campaign.py tests/test_multisite.py 2>&1 | tail -3; then
    TEST_RC=0; else TEST_RC=1; fi
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  TWIN=$("$PY" scripts/site/twin_check.py | tail -1) || true
  log "twin: $TWIN"
fi

# (6) site layout + fingerprint
INIT=$(PYTHONPATH=$CODE/src "$PY" -m betadecay_rt.siteagent "$SITE_ROOT" init ${NAME:+--name "$NAME"} | tail -1)
KEY=$(echo "${INIT#BDRT-JSON:}" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["result"]["fingerprint"]["numerics_key"])')
log "site root $SITE_ROOT numerics_key $KEY"
echo "BDRT-JSON:{\"ok\":true,\"result\":{\"code\":\"$CODE\",\"site_root\":\"$SITE_ROOT\",\"python\":\"$PY\",\"arch\":\"$ARCH\",\"numerics_key\":\"$KEY\",\"tests\":\"$TEST_RC\",\"twin\":${TWIN:-null}}}"
