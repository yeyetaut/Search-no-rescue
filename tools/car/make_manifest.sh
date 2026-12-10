#!/bin/bash
# Writes the md5 manifest preflight.sh checks the car's sar_mission against (10 Dec 2026). Run on the LAPTOP after a
# deploy, from the repo root:  bash tools/car/make_manifest.sh  -> copies it to car:~/maps/expected_md5.txt
set -euo pipefail
cd "$(dirname "$0")/../../sar_mission"
OUT=$(mktemp)
find sar_mission config launch -type f \( -name '*.py' -o -name '*.yaml' \) ! -path '*/__pycache__/*' | sort \
  | while read -r f; do echo "$(md5 -q "$f")  $f"; done > "$OUT"
REF="$(git rev-parse --short HEAD)$(git diff --quiet -- . || echo '+local')"
echo "$REF" > "$OUT.ref"
scp -q "$OUT" car:maps/expected_md5.txt && scp -q "$OUT.ref" car:maps/expected_md5.txt.ref
echo "manifest: $(wc -l < "$OUT") files, ref $REF -> car:~/maps/expected_md5.txt"
rm -f "$OUT" "$OUT.ref"
