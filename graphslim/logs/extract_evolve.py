#!/usr/bin/env python3
import re
import os
import pandas as pd
import numpy as np
import sys

# Regex patterns for parsing log files
pattern_iter = re.compile(r"K-Means converged at iteration\s+(\d+)")
pattern_test = re.compile(r"Test Mean Accuracy:\s+([\d\.]+)\s*\+/-\s*([\d\.]+)")
pattern_evaluation_time = re.compile(r"\[Time\] evaluation:\s+([\d\.]+)\s*s")

def parse_log_file(filepath):
    """
    Extracts K-Means iteration counts, the last test accuracy, and the last evaluation time from a log file.

    Args:
        filepath (str): Path to the log file.

    Returns:
        tuple: iterations (list), test_acc (float), eval_time (float)
    """
    iterations = []
    test_acc = np.nan
    eval_time = np.nan

    try:
        with open(filepath, "r") as f:
            for line in f:
                match_iter = pattern_iter.search(line)
                if match_iter:
                    iterations.append(int(match_iter.group(1)))
                
                match_test = pattern_test.search(line)
                if match_test:
                    test_acc = float(match_test.group(1))
                
                match_eval = pattern_evaluation_time.search(line)
                if match_eval:
                    eval_time = float(match_eval.group(1))
    except Exception as e:
        print(f"Error reading {filepath}: {e}", file=sys.stderr)
    
    return iterations, test_acc, eval_time

def collect_splits(dataset_name, approach_label, split_labels, log_dir, method_suffix="eca"):
    """
    Collects data from log files for a specific dataset and approach.

    Args:
        dataset_name (str): Name of the dataset.
        approach_label (str): Approach label (e.g., "non-Evolve", "Evolve").
        split_labels (list of str): List of split labels.
        log_dir (str): Directory containing log files.
        method_suffix (str): Method suffix in log filenames.

    Returns:
        list of dict: Extracted data for each split and each class.
    """
    rows = []
    for split in split_labels:
        filename = f"{dataset_name}_{method_suffix}_{split}.log"
        filepath = os.path.join(log_dir, filename)
        
        if not os.path.isfile(filepath):
            print(f"Warning: Log file {filepath} does not exist. Skipping.", file=sys.stderr)
            rows.append({
                "dataset": dataset_name,
                "approach": approach_label,
                "split": split,
                "class_index": np.nan,
                "iteration": np.nan,
                "test_acc": np.nan,
                "evaluation_time_div_10": np.nan,
                "log_file": filename,
            })
            continue
        
        iterations, test_acc, eval_time = parse_log_file(filepath)
        
        for class_idx, iter_count in enumerate(iterations):
            rows.append({
                "dataset": dataset_name,
                "approach": approach_label,
                "split": split,
                "class_index": class_idx,
                "iteration": iter_count,
                "test_acc": test_acc,
                "evaluation_time_div_10": eval_time / 10 if not np.isnan(eval_time) else np.nan,
                "log_file": filename,
            })
    return rows

def main():
    LOG_DIRS = {
        "non-Evolve": "./eca",
        "Evolve": "./evolve_2"
    }

    split_labels = ["1", "1+2", "1+2+3", "1+2+3+4", "1+2+3+4+5"]
    datasets = ["cora", "citeseer", "pubmed", "flickr", "ogbn-arxiv", "ogbn-products", "reddit"]
    method_suffix = "eca"

    for dataset in datasets:
        all_rows = []
        for approach_label, log_dir in LOG_DIRS.items():
            rows = collect_splits(
                dataset_name=dataset,
                approach_label=approach_label,
                split_labels=split_labels,
                log_dir=log_dir,
                method_suffix=method_suffix
            )
            all_rows.extend(rows)
        
        if not all_rows:
            print(f"No data extracted for {dataset}. Skipping CSV generation.", file=sys.stderr)
            continue

        df = pd.DataFrame(all_rows)
        output_csv = f"{dataset}_kmeans_iterations.csv"
        df.to_csv(output_csv, index=False)
        print(f"Saved {output_csv} with {len(df)} rows.")

if __name__ == "__main__":
    main()

