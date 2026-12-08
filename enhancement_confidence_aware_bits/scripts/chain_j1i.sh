#!/usr/bin/env bash
# Runs J1i (J1's groups + random imatrix) after the follow-up queue (N2, C+) has finished.
# Uses step6_final.sh unchanged, via its CONFIGS override. One GPU job at a time.
cd "$(dirname "$0")/.."
while kill -0 68800 2>/dev/null; do sleep 15; done
echo "- $(date '+%F %T') STEP 6: follow-up queue finished; running J1i (user request: J1 groups + random imatrix)." >> LOG.md
CONFIGS="J1i" scripts/step6_final.sh >> logs/step6_driver.log 2>&1
echo "- $(date '+%F %T') STEP 6: ALL RUNS FINISHED (J1i chain done)." >> LOG.md
