#!/bin/bash
# =============================================================================
# PoisonPill - FashionMNIST Experiments (Tables 1 & 2)
#
# Table 1: 50 clients, 20% malicious (nbyz=10), IID & Non-IID
# Table 2: 50 clients, 10% malicious (nbyz=5),  IID & Non-IID
#
# For each (attack, defense, bias) combination, runs all 6 dynamic patterns.
# The paper reports the MAX error rate across all patterns (Section 5.4).
# Use scripts/collect_results.py to aggregate results.
#
# Usage: bash scripts/run_fmnist.sh [GPU_ID]
# =============================================================================

GPU=${1:-0}

DATASET="FashionMNIST"
NET="cnn"
NITER=2001
LOCAL_ITER=1
BATCH_SIZE=32
LR=0.5

DEFENSES=("fedavg" "fltrust" "mkrum" "bulyan" "median" "trim" "fldetector")
ATTACKS=("sign_flip" "trim_attack" "krum_attack" "minmax_agnostic")
PATTERNS=("allmax" "oneallmax" "convmax" "fcmax" "convonemax" "fconemax")

# --- Table 1: 20% malicious clients ---
NWORKERS=50
NBYZ=10

echo "=== Table 1: FashionMNIST, ${NWORKERS} clients, ${NBYZ} malicious ==="

for BIAS in 0.1 0.5; do
    DATA_TYPE="IID"
    if [ "$BIAS" = "0.5" ]; then DATA_TYPE="Non-IID"; fi

    for AGG in "${DEFENSES[@]}"; do
        # Baseline (no attack)
        echo "[No Attack | ${AGG} | ${DATA_TYPE}]"
        python main.py --dataset ${DATASET} --net ${NET} --aggregation ${AGG} \
            --byz_type no --nworkers ${NWORKERS} --nbyz ${NBYZ} --bias ${BIAS} \
            --niter ${NITER} --local_iter ${LOCAL_ITER} --batch_size ${BATCH_SIZE} \
            --lr ${LR} --gpu ${GPU} &

        for ATK in "${ATTACKS[@]}"; do
            # Original attack (without PoisonPill)
            echo "[${ATK} | ${AGG} | ${DATA_TYPE}]"
            python main.py --dataset ${DATASET} --net ${NET} --aggregation ${AGG} \
                --byz_type ${ATK} --nworkers ${NWORKERS} --nbyz ${NBYZ} --bias ${BIAS} \
                --niter ${NITER} --local_iter ${LOCAL_ITER} --batch_size ${BATCH_SIZE} \
                --lr ${LR} --gpu ${GPU} &

            # PoisonPill-enhanced: run ALL 6 patterns
            for PAT in "${PATTERNS[@]}"; do
                echo "[${ATK} + PoisonPill(${PAT}) | ${AGG} | ${DATA_TYPE}]"
                python main.py --dataset ${DATASET} --net ${NET} --aggregation ${AGG} \
                    --byz_type ${ATK} --poison_pill --pattern ${PAT} \
                    --nworkers ${NWORKERS} --nbyz ${NBYZ} --bias ${BIAS} \
                    --niter ${NITER} --local_iter ${LOCAL_ITER} --batch_size ${BATCH_SIZE} \
                    --lr ${LR} --gpu ${GPU} &
            done
        done
        wait  # Wait per defense to limit concurrent processes
    done
done

echo "Table 1 experiments complete."

# --- Table 2: 10% malicious clients ---
NBYZ=5

echo "=== Table 2: FashionMNIST, ${NWORKERS} clients, ${NBYZ} malicious ==="

for BIAS in 0.1 0.5; do
    DATA_TYPE="IID"
    if [ "$BIAS" = "0.5" ]; then DATA_TYPE="Non-IID"; fi

    for AGG in "${DEFENSES[@]}"; do
        for ATK in "${ATTACKS[@]}"; do
            python main.py --dataset ${DATASET} --net ${NET} --aggregation ${AGG} \
                --byz_type ${ATK} --nworkers ${NWORKERS} --nbyz ${NBYZ} --bias ${BIAS} \
                --niter ${NITER} --local_iter ${LOCAL_ITER} --batch_size ${BATCH_SIZE} \
                --lr ${LR} --gpu ${GPU} &

            for PAT in "${PATTERNS[@]}"; do
                python main.py --dataset ${DATASET} --net ${NET} --aggregation ${AGG} \
                    --byz_type ${ATK} --poison_pill --pattern ${PAT} \
                    --nworkers ${NWORKERS} --nbyz ${NBYZ} --bias ${BIAS} \
                    --niter ${NITER} --local_iter ${LOCAL_ITER} --batch_size ${BATCH_SIZE} \
                    --lr ${LR} --gpu ${GPU} &
            done
        done
        wait
    done
done

echo "Table 2 experiments complete."
