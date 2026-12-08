#!/usr/bin/env bash
# Waits for the first step-6 queue (old config list, stops at the removed TS1 label) to exit,
# then re-runs step 6 with the final list; finished configurations are skipped.
cd "$(dirname "$0")/.."
while kill -0 68454 2>/dev/null; do sleep 15; done
echo "- $(date '+%F %T') STEP 6: first queue exited (expected stop at removed label TS1 after J2). Re-running step 6 with the final list; finished configs are skipped." >> LOG.md
scripts/step6_final.sh >> logs/step6_driver.log 2>&1
