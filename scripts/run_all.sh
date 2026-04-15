#!/bin/bash
# =============================================================================
# PoisonPill - Run all main-text experiments (Tables 1, 2, 3)
#
# Usage: bash scripts/run_all.sh [GPU_ID]
# =============================================================================

GPU=${1:-0}

echo "=== PoisonPill: Reproducing all main-text experiments ==="
echo "GPU: ${GPU}"
echo ""

echo "--- FashionMNIST (Tables 1 & 2) ---"
bash scripts/run_fmnist.sh ${GPU}

echo ""
echo "--- CIFAR-10 (Table 3) ---"
bash scripts/run_cifar10.sh ${GPU}

echo ""
echo "=== All experiments complete ==="
echo "Run 'python scripts/collect_results.py' to aggregate results."
