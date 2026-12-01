#!/bin/bash
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
# Compress the four result folders (made by select_samples.py) into four files beside them, restore and verify each:
#   best-results.compressed.out            lossless planes (bit for bit)
#   worst-results.compressed.out           lossless planes
#   best-results-fixed12.compressed.out    fixed12, 3 decimals (the codec those folders were ranked by)
#   worst-results-fixed12.compressed.out   fixed12, 3 decimals
#   restored/<folder>/*.f32                the decompressed files
#   ./compress.sh                         # the four result folders
#   ./compress.sh best-results            # chosen folders (a name ending in -fixed12 gets fixed12, others lossless)
#   ./compress.sh --figures               # also draw <folder>/figures/ (entropy_analysis.py)
# ./cleanup.sh removes restored/ and every *.compressed.out.
cd "$(dirname "$0")" || exit 1
FIG=0; FOLDERS=()
for a in "$@"; do [ "$a" = "--figures" ] && FIG=1 || FOLDERS+=("$a"); done
[ ${#FOLDERS[@]} -eq 0 ] && FOLDERS=(best-results worst-results best-results-fixed12 worst-results-fixed12)
fail=0
for d in "${FOLDERS[@]}"; do
  d=${d%/}
  [ -f "$d/manifest.json" ] || { echo "== $d: no manifest.json (make it with select_samples.py)"; fail=1; continue; }
  case "$d" in *-fixed12) CODEC=(--codec fixed12 --decimals 3);; *) CODEC=(--codec planes);; esac
  echo "== $d (${CODEC[*]})"
  python3 compress.py "$d" "${CODEC[@]}" || fail=1                                       # -> $d.compressed.out
  python3 decompress.py "$d" || fail=1                                                   # -> restored/$d/
  python3 verify.py "$d" | tail -n 1; [ "${PIPESTATUS[0]}" -eq 0 ] || fail=1               # $d.compressed.out against the originals
  python3 verify.py "$d" --against "restored/$d" | tail -n 1; [ "${PIPESTATUS[0]}" -eq 0 ] || fail=1   # the restored files against the originals
  if [ $FIG -eq 1 ]; then python3 entropy_analysis.py --samples "$d" > "$d/entropy.txt" && echo "   figures: $d/figures/" || fail=1; fi
done
echo; ls -l *.compressed.out 2>/dev/null | awk '{printf "   %12s bytes  %s\n", $5, $9}'
[ $fail -eq 0 ] && echo "ALL PASS" || { echo "SOMETHING FAILED"; exit 1; }
