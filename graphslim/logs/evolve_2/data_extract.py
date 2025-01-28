import os
import re
import math
import csv

# Directory of ECA logs
LOG_DIR = "/mnt/scratch/yangji73/gsb/Clustering-GC/graphslim/logs/eca"

# Regex patterns for fields we want
LINE_PATTERNS = {
    'train_nodes': re.compile(r"train nodes num:\s*(\d+)"),
    'val_nodes':   re.compile(r"val nodes num:\s*(\d+)"),
    'test_nodes':  re.compile(r"test nodes num:\s*(\d+)"),
    'total_nodes': re.compile(r"total nodes num:\s*(\d+)"),
    # Searching for something like: "'reduction_rate': 0.5"
    'training_reduction': re.compile(r"'reduction_rate':\s*([\d.]+)")
}

def parse_log_file(filepath):
    """
    Parse a single ECA log file and return a dict:
      {
         'train_nodes': int,
         'val_nodes': int,
         'test_nodes': int,
         'total_nodes': int,
         'reduction_rate_training': float,
         ...
      }
    """
    result = {}
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            for key, pattern in LINE_PATTERNS.items():
                match = pattern.search(line)
                if match:
                    if key == 'training_reduction':
                        result['reduction_rate_training'] = float(match.group(1))
                    else:
                        result[key] = int(match.group(1))
    return result

def split_from_filename(filename):
    """
    Extract (dataset, split_str) from filenames like: citeseer_eca_1+2+3+4+5.log
    e.g. => ("citeseer", "1+2+3+4+5")
    """
    base = os.path.splitext(filename)[0]  # "citeseer_eca_1+2+3+4+5"
    if "_eca_" in base:
        # split once
        dataset, split_str = base.split("_eca_", 1)
    else:
        # fallback
        dataset = base
        split_str = ""
    return dataset, split_str

def numeric_timestamp(split_str):
    """
    For "1+2+3+4+5" => 5 (take the largest integer).
    For "1+2" => 2, etc. If empty or invalid, return 0.
    """
    if not split_str:
        return 0
    try:
        # split by plus sign, convert each to int, take max
        ts = max(int(x) for x in split_str.split("+"))
        return ts
    except:
        return 0

# Grab all .log files
all_logs = sorted(f for f in os.listdir(LOG_DIR) if f.endswith(".log"))

# data structure:
# results[dataset][split_str] = {
#    'train_nodes': ...,
#    'val_nodes':   ...,
#    'test_nodes':  ...,
#    'total_nodes': ...,
#    'reduction_rate_training': ...
# }
results = {}

for logname in all_logs:
    filepath = os.path.join(LOG_DIR, logname)
    dataset, split_str = split_from_filename(logname)
    parsed = parse_log_file(filepath)
    if not parsed:
        continue
    if dataset not in results:
        results[dataset] = {}
    results[dataset][split_str] = parsed

# Now compute "# new training nodes" as (previous - current)
# We'll sort splits by numeric timestamp, then for each consecutive pair, do the difference
# and also compute # new synthetic as difference * reduction_rate
for dataset, split_info in results.items():
    # make a list of (timestamp, split_str, data)
    entries = []
    for sstr, data in split_info.items():
        t = numeric_timestamp(sstr)
        entries.append((t, sstr, data))
    # sort ascending by t
    entries.sort(key=lambda x: x[0])

    # track the "previous" training node count, so we can do previous - current
    # we'll do it in ascending order
    prev_train = None
    for i, (t, sstr, data) in enumerate(entries):
        cur_train = data.get('train_nodes', 0)
        rr = data.get('reduction_rate_training', 0.0)
        if prev_train is None:
            # first one has no previous
            data['new_train_nodes'] = None
            data['new_synthetic_nodes'] = None
        else:
            # user requests "previous - current"
            diff = prev_train - cur_train
            data['new_train_nodes'] = diff
            data['new_synthetic_nodes'] = int(round(diff * rr))
        prev_train = cur_train

# Next, write out CSV with one row per (dataset, split).
# For convenience, we will include the numeric timestamp so you can see the order.
# Columns: dataset, split_str, timestamp, train_nodes, val_nodes, test_nodes, total_nodes,
#          reduction_rate_training, new_train_nodes, new_synthetic_nodes
csv_path = "eca_results.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as fout:
    writer = csv.writer(fout)
    header = [
        "dataset",
        "split_str",
        "timestamp",
        "train_nodes",
        "val_nodes",
        "test_nodes",
        "total_nodes",
        "reduction_rate_training",
        "new_train_nodes",
        "new_synthetic_nodes"
    ]
    writer.writerow(header)

    for dataset, split_info in results.items():
        # sort them in ascending timestamp
        entries = []
        for sstr, data in split_info.items():
            t = numeric_timestamp(sstr)
            entries.append((t, sstr, data))
        entries.sort(key=lambda x: x[0])

        for (t, sstr, data) in entries:
            train_nodes = data.get('train_nodes', None)
            val_nodes = data.get('val_nodes', None)
            test_nodes = data.get('test_nodes', None)
            total_nodes = data.get('total_nodes', None)
            rr_training = data.get('reduction_rate_training', None)
            new_train = data.get('new_train_nodes', None)
            new_synth = data.get('new_synthetic_nodes', None)

            row = [
                dataset,
                sstr,
                t,
                train_nodes,
                val_nodes,
                test_nodes,
                total_nodes,
                rr_training,
                new_train,
                new_synth
            ]
            writer.writerow(row)

print(f"Done! Results CSV written to: {csv_path}")

