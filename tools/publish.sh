#!/bin/zsh
# Commit and push the scan's public outputs (catalog/ and scan/ only) to GitHub.
# Called at the end of every `scan.py run` (finish() in src/scan.py); safe to run by hand.
# Only these two folders are ever staged, so nothing else in the working tree is published by accident.
cd "$(dirname "$0")/.." || exit 1
[ -d .git ] || { echo "publish: not a git repo"; exit 0; }
git add -A catalog scan
if git diff --cached --quiet; then echo "publish: nothing new"; exit 0; fi
summary=$(python3 -c "import json;s=json.load(open('catalog/summary.json'));print(f\"{s['n_tiles']} tiles, {s['n_candidates']} candidates, {s['n_confirmed_new_objects']} confirmed\")" 2>/dev/null)
git commit -q -m "Scan update $(date -u +%Y-%m-%dT%H:%MZ): ${summary}" -- catalog scan || exit 1
GIT_TERMINAL_PROMPT=0 git push -q origin main && echo "publish: pushed ($summary)" || echo "publish: push failed; commit kept locally, will go out with the next push"
