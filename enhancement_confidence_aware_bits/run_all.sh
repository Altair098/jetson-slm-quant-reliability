#!/usr/bin/env bash
# Reproduce the whole CABA enhancement from scratch, in order.
# Needs: the Orin, the paper's files in ~/tinyml (read-only), passwordless
# "sudo -n tee /proc/sys/vm/drop_caches" (already set up for the paper), internet for step 1.
# Every step is re-runnable: finished model files and result files are skipped.
set -euo pipefail
cd "$(dirname "$0")"
PY=$(python3 -c "import json,os;print(os.path.expanduser(json.load(open('config.yaml'))['paths']['python']))")
NEW=tools/llama.cpp-new
COMMIT=307ffd87481d64aea413003ac9e798669f06d4ce     # llama.cpp commit used for llama-quantize

# ---- Step 1: build the newer quantizer (CPU only, llama-quantize only) -------------------
if [ ! -x "$NEW/build/bin/llama-quantize" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "$NEW"
    # --depth 1 takes the newest commit; to get exactly the same one use:
    #   git -C "$NEW" fetch --depth 1 origin "$COMMIT" && git -C "$NEW" checkout "$COMMIT"
    git -C "$NEW" fetch --depth 1 origin "$COMMIT" && git -C "$NEW" checkout -q "$COMMIT"
    cmake -S "$NEW" -B "$NEW/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
          -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
    cmake --build "$NEW/build" -j "$(nproc)" --target llama-quantize
    find "$NEW/build" -name "*.o" -delete                 # save disk
fi

# ---- Step 0: sanity check (paper pipeline reproduces the paper's Q8_0 file bit-exactly) --
"$PY" src/serve_and_score.py SANITY-Q8_0 "../$("$PY" -c "import json;print(json.load(open('config.yaml'))['paths']['q8_model'])")" \
      results/sanity arc --limit 20

# ---- Step 2: baselines B1-B6 from the F16 file with the new quantizer ---------------------
"$PY" src/quantize.py B1 B2 B3 B4 B5 B6

# ---- Step 3: the pre-registration is the "preregistration" block of config.yaml ------------
# (its SHA256 is in logs/preregistration.sha256; nothing to run)

# ---- Step 4: 14 sensitivity probes on the FIT split (no energy) ---------------------------
scripts/step4_probes.sh

# ---- Step 5: scores + greedy allocation (fit data only), then build allocated models ------
"$PY" src/probes.py analyze          # -> results/tables/probes.csv, allocation.json, figure
# (allocated model files are built just before their evaluation in step 6, to save disk)

# ---- Step 6: final evaluation on TEST with energy, one configuration at a time -------------
scripts/step6_final.sh

# ---- Step 7: tables and figures --------------------------------------------------------------
"$PY" src/evaluate.py report
