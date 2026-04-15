#!/bin/bash
# =============================================================================
# PoisonPill - CIFAR-10 Experiments (Table 3)
#
# Table 3: 30 clients, 20% malicious (nbyz=6), IID & Non-IID
# Uses AlexNet architecture
#
# Usage: bash scripts/run_cifar10.sh [GPU_ID]
# =============================================================================

GPU=${1:-0}

DATASET="CIFAR-10"
NET="alexnet"
NITER=2001
LOCAL_ITER=5
BATCH_SIZE=64
LR=0.5
NWORKERS=30
NBYZ=6

DEFENSES=("fedavg" "fltrust" "mkrum" "bulyan" "median" "trim" "fldetector")
ATTACKS=("sign_flip" "trim_attack" "krum_attack" "minmax_agnostic")
PATTERNS=("allmax" "oneallmax" "convmax" "fcmax" "convonemax" "fconemax")

echo "=== Table 3: CIFAR-10, ${NWORKERS} clients, ${NBYZ} malicious ==="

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
            # Original attack
            echo "[${ATK} | ${AGG} | ${DATA_TYPE}]"
            python main.py --dataset ${DATASET} --net ${NET} --aggregation ${AGG} \
                --byz_type ${ATK} --nworkers ${NWORKERS} --nbyz ${NBYZ} --bias ${BIAS} \
                --niter ${NITER} --local_iter ${LOCAL_ITER} --batch_size ${BATCH_SIZE} \
                --lr ${LR} --gpu ${GPU} &

            # PoisonPill-enhanced: all 6 patterns
            for PAT in "${PATTERNS[@]}"; do
                echo "[${ATK} + PoisonPill(${PAT}) | ${AGG} | ${DATA_TYPE}]"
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

echo "CIFAR-10 experiments (Table 3) complete."
