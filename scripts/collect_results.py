"""
Collect and aggregate PoisonPill experiment results.

Reads error rates from output directories, then for each
(attack, defense, data_distribution) combination, reports the MAXIMUM
error rate across all 6 dynamic patterns — matching the paper's Tables 1-3.

Usage:
    python scripts/collect_results.py [--output_dir ./output]
"""

import os
import argparse
import csv
from collections import defaultdict


PATTERNS = ["allmax", "oneallmax", "convmax", "fcmax", "convonemax", "fconemax"]
DEFENSES = ["fedavg", "fltrust", "mkrum", "bulyan", "median", "trim", "fldetector"]
ATTACKS = ["no", "sign_flip", "trim_attack", "krum_attack", "minmax_agnostic"]


def parse_log_name(dirname):
    """Parse experiment config from output directory name.

    Formats:
      PoisonPill: {agg}_poisonpill_{byz_type}_{pattern}_{prune_ratio}_{bias}
      Baseline:   {agg}_{byz_type}_{prune_ratio}_{bias}
    """
    info = {"dir": dirname}

    if "poisonpill" in dirname:
        info["poison_pill"] = True
        # Split on _poisonpill_ to separate aggregation from the rest
        before_pp, after_pp = dirname.split("_poisonpill_", 1)
        info["aggregation"] = before_pp

        # Find pattern (match longest first to avoid "allmax" matching in "oneallmax")
        sorted_patterns = sorted(PATTERNS, key=len, reverse=True)
        for pat in sorted_patterns:
            # Pattern must appear as a complete segment between underscores
            segments = after_pp.split("_")
            # Try to find pattern as a single segment or combined segments
            for i in range(len(segments)):
                candidate = segments[i]
                if candidate == pat:
                    info["pattern"] = pat
                    info["byz_type"] = "_".join(segments[:i])
                    info["bias"] = segments[-1]
                    info["prune_ratio"] = segments[-2] if len(segments) > i + 2 else "0.0"
                    break
            if "pattern" in info:
                break
    else:
        info["poison_pill"] = False
        info["pattern"] = None
        # Format: {agg}_{byz_type}_{prune_ratio}_{bias}
        # Last two segments are always prune_ratio and bias (both numeric)
        parts = dirname.split("_")
        info["bias"] = parts[-1]
        info["prune_ratio"] = parts[-2]
        # aggregation is the first known defense name
        for agg in DEFENSES:
            if dirname.startswith(agg + "_"):
                info["aggregation"] = agg
                # byz_type is everything between agg and prune_ratio_bias
                middle = "_".join(parts[1:-2])  # skip agg and last two
                # Remove agg prefix from middle if agg has underscores
                agg_parts = agg.split("_")
                info["byz_type"] = "_".join(parts[len(agg_parts):-2])
                break

    return info


def read_final_error(output_dir, dirname):
    """Read the final error rate from an experiment's output.

    Tries err.txt first (final summary), then falls back to acc.txt (per-iteration).
    """
    # Try err.txt first (has final result even if acc.txt was cleaned)
    err_path = os.path.join(output_dir, dirname, "err.txt")
    if os.path.exists(err_path):
        with open(err_path, 'r') as f:
            for line in f:
                line = line.strip()
                # Look for lines with numbers (skip header)
                parts = line.split()
                if len(parts) >= 1:
                    try:
                        val = float(parts[0])
                        return val
                    except ValueError:
                        continue

    # Fall back to acc.txt (last line's error column)
    acc_path = os.path.join(output_dir, dirname, "acc.txt")
    if os.path.exists(acc_path):
        last_err = None
        with open(acc_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or not line[0].isdigit():
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        last_err = float(parts[1])  # error_rate column
                    except ValueError:
                        continue
        return last_err

    return None


def main():
    parser = argparse.ArgumentParser(description="Collect PoisonPill results")
    parser.add_argument("--output_dir", default="./output", help="Output directory")
    parser.add_argument("--csv_out", default="results.csv", help="Output CSV file")
    args = parser.parse_args()

    if not os.path.exists(args.output_dir):
        print(f"Output directory {args.output_dir} not found.")
        return

    # Collect all results
    results = []
    failed = []
    for dirname in sorted(os.listdir(args.output_dir)):
        dirpath = os.path.join(args.output_dir, dirname)
        if not os.path.isdir(dirpath):
            continue

        info = parse_log_name(dirname)
        if "aggregation" not in info:
            failed.append(dirname)
            continue

        err = read_final_error(args.output_dir, dirname)
        if err is not None:
            info["error_rate"] = err
            results.append(info)

    if not results:
        print("No results found.")
        return

    # Separate into categories
    baseline_no_attack = []
    baseline_attack = []
    pill_groups = defaultdict(list)

    for r in results:
        if r.get("byz_type") == "no":
            baseline_no_attack.append(r)
        elif r["poison_pill"]:
            key = (r["byz_type"], r["aggregation"], r["bias"])
            pill_groups[key].append(r)
        else:
            baseline_attack.append(r)

    # Print summary table
    print("=" * 90)
    print("  RESULTS SUMMARY: Original Attack vs + PoisonPill (best pattern)")
    print("=" * 90)

    for bias_val, bias_name in [("0.1", "IID"), ("0.5", "Non-IID")]:
        print(f"\n--- {bias_name} (bias={bias_val}) ---")

        # No attack baselines
        print(f"\n  No Attack Baselines:")
        for agg in DEFENSES:
            for r in baseline_no_attack:
                if r["aggregation"] == agg and r["bias"] == bias_val:
                    print(f"    {agg:12s}: {r['error_rate']:.4f}")

        for atk in ["sign_flip", "trim_attack", "krum_attack", "minmax_agnostic"]:
            print(f"\n  {atk}:")
            print(f"    {'Defense':12s} | {'Original':>10s} | {'+PoisonPill':>11s} | {'Best Pat':10s}")
            print(f"    {'-'*12}-+-{'-'*10}-+-{'-'*11}-+-{'-'*10}")

            for agg in DEFENSES:
                # Original
                orig = "---"
                for r in baseline_attack:
                    if r["aggregation"] == agg and r.get("byz_type") == atk and r["bias"] == bias_val:
                        orig = f"{r['error_rate']:.4f}"

                # PoisonPill best
                key = (atk, agg, bias_val)
                if key in pill_groups:
                    best = max(pill_groups[key], key=lambda x: x["error_rate"])
                    pill_str = f"{best['error_rate']:.4f}"
                    pat_str = best["pattern"]
                else:
                    pill_str = "---"
                    pat_str = ""

                print(f"    {agg:12s} | {orig:>10s} | {pill_str:>11s} | {pat_str:10s}")

    # Write CSV
    with open(args.csv_out, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "Data Distribution", "Attack", "Aggregation",
            "Error Rate (Original)", "Error Rate (+PoisonPill)", "Best Pattern",
            "allmax", "oneallmax", "convmax", "fcmax", "convonemax", "fconemax"
        ])

        for bias_val, bias_name in [("0.1", "IID"), ("0.5", "Non-IID")]:
            for atk in ["sign_flip", "trim_attack", "krum_attack", "minmax_agnostic"]:
                for agg in DEFENSES:
                    # Original
                    orig = ""
                    for r in baseline_attack:
                        if r["aggregation"] == agg and r.get("byz_type") == atk and r["bias"] == bias_val:
                            orig = f"{r['error_rate']:.4f}"

                    # Per-pattern
                    key = (atk, agg, bias_val)
                    pat_vals = {}
                    for r in pill_groups.get(key, []):
                        pat_vals[r["pattern"]] = f"{r['error_rate']:.4f}"

                    best_pill = ""
                    best_pat = ""
                    if pill_groups.get(key):
                        best = max(pill_groups[key], key=lambda x: x["error_rate"])
                        best_pill = f"{best['error_rate']:.4f}"
                        best_pat = best["pattern"]

                    writer.writerow([
                        bias_name, atk, agg, orig, best_pill, best_pat,
                        pat_vals.get("allmax", ""),
                        pat_vals.get("oneallmax", ""),
                        pat_vals.get("convmax", ""),
                        pat_vals.get("fcmax", ""),
                        pat_vals.get("convonemax", ""),
                        pat_vals.get("fconemax", ""),
                    ])

    print(f"\n\nCSV written to {args.csv_out}")
    print(f"  Baselines (no attack): {len(baseline_no_attack)}")
    print(f"  Original attacks: {len(baseline_attack)}")
    print(f"  PoisonPill runs: {sum(len(v) for v in pill_groups.values())}")
    print(f"  PoisonPill groups: {len(pill_groups)}")
    if failed:
        print(f"  Failed to parse: {len(failed)} dirs")


if __name__ == "__main__":
    main()
