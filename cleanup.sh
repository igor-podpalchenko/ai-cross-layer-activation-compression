#!/bin/bash
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
# Remove what compress.sh / compress.py / decompress.py made: the restored/ folder and every compressed .out file
# (<folder>.compressed.out here, and older compressed*.out files inside the folders). The samples, the result folders'
# .f32 files, manifests and figures stay.
cd "$(dirname "$0")" || exit 1
n=0
for f in *.compressed.out compressed*.out */compressed*.out; do [ -f "$f" ] && { rm -f "$f"; echo "removed $f"; n=$((n + 1)); }; done
for d in restored */restored; do [ -d "$d" ] && { rm -rf "$d"; echo "removed $d/"; n=$((n + 1)); }; done
echo "cleanup: $n item(s) removed"
