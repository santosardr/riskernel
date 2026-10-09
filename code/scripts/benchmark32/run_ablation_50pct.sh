#!/bin/bash
set -e
source /home/anderson/venvris/bin/activate
cd /home/anderson/repos/riskernel/code

OUT_CSV="/home/anderson/repos/riskernel/code/scripts/benchmark32/results_ablation_50pct_32k.csv"
LOG_FILE="/home/anderson/repos/riskernel/code/scripts/benchmark32/ablation_50pct.log"

echo "=== INICIANDO EXPERIMENTO DE ABLACAO RIS 50pct ===" > "$LOG_FILE"
date >> "$LOG_FILE"

python3 scripts/benchmark32/run_benchmark.py \
    --threads 8 \
    --models "qwen2" \
    --windows "32768" \
    --densities "0.50" \
    --n_seeds "1" \
    --rope_type "linear" \
    --ris_mode "stochastic" \
    --qa_dataset "scripts/benchmark32/qa_dataset.json" \
    --out_csv "$OUT_CSV" >> "$LOG_FILE" 2>&1

echo "=== EXPERIMENTO DE ABLACAO FINALIZADO COM SUCESSO ===" >> "$LOG_FILE"
date >> "$LOG_FILE"
