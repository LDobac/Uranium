#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/tools/build_common.sh"
TP="$ROOT/third_party"
TREE="${URANIUM_OPENBW_TREE:-$TP}"
mkdir -p "$TREE"
TREE="$(cd "$TREE" && pwd)"
OPENBW_URL="$(pin openbw_url)"
OPENBW_COMMIT="$(pin openbw_commit)"
BWAPI_URL="$(pin bwapi_url)"
BWAPI_COMMIT="$(pin bwapi_commit)"
JOBS="${JOBS:-$(nproc)}"

git_fetch_pinned "$TREE/openbw" "$OPENBW_URL" "$OPENBW_COMMIT"
git_fetch_pinned "$TREE/bwapi" "$BWAPI_URL" "$BWAPI_COMMIT"
for p in "$TP"/patches/0*-openbw-*.patch; do [[ -e "$p" ]] && git_apply_patch "$TREE/openbw" "$p" "[build]"; done
for p in "$TP"/patches/0*-bwapi-*.patch; do [[ -e "$p" ]] && git_apply_patch "$TREE/bwapi" "$p" "[build]"; done

cmake -S "$TREE/bwapi" -B "$TREE/bwapi/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DOPENBW_DIR="$TREE/openbw" \
  -DOPENBW_ENABLE_UI=0 \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_CXX_FLAGS="-include cstdint"
cmake --build "$TREE/bwapi/build" -j "$JOBS"

echo "[build] done:"
find "$TREE/bwapi/build" -maxdepth 3 -type f \( -name 'BWAPILauncher' -o -name '*.so' \) -printf '  %p\n'
