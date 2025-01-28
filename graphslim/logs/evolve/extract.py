#!/usr/bin/env python3

import re
import glob
import os

# Regexes for "Test Mean Accuracy" and "[Time] reduce:"
test_acc_pattern = re.compile(r"Test Mean Accuracy:\s+([\d.]+)\s*\+/-\s*([\d.]+)")
reduce_time_pattern = re.compile(r"\[Time\] reduce:\s+([\d.]+)\s*s")

def parse_filename(fname):
    """
    Given a filename like 'ogbn-arxiv_kcenter_1+2+3.log',
    return (dataset='ogbn-arxiv', method='kcenter', si='1+2+3').
    """
    base = os.path.basename(fname)  # e.g. "ogbn-arxiv_kcenter_1+2+3.log"
    name, _ = os.path.splitext(base)  # "ogbn-arxiv_kcenter_1+2+3"

    parts = name.split("_")  # ["ogbn-arxiv", "kcenter", "1+2+3"]
    if len(parts) < 3:
        return (None, None, None)
    dataset = parts[0]  # "ogbn-arxiv"
    method = parts[1]   # "kcenter"
    # If the SI portion is "1+2+3+4+5", it remains as a single string: "1+2+3+4+5"
    si = "_".join(parts[2:])
    return (dataset, method, si)

def parse_si(si_str):
    """
    Convert an SI string like "1+2+3" or "1+2+3+4+5" into a list of ints [1,2,3,...]
    so we can sort them numerically. e.g. "1+2+3+4+5" -> [1,2,3,4,5].
    """
    # Just split on '+' and convert each piece to int
    parts = si_str.split("+")
    try:
        return list(map(int, parts))
    except ValueError:
        # If there's any unexpected format, return an empty list so it sorts last
        return []

# 1) Collect all logs and parse them
parsed_logs = []

for logfile in glob.glob("*.log"):
    dataset, method, si = parse_filename(logfile)

    test_mean_acc = None
    test_std      = None
    reduce_time   = None

    # 2) Scan the file for lines matching our patterns
    with open(logfile, "r") as f:
        for line in f:
            # e.g. "Test Mean Accuracy: 39.80 +/- 1.12"
            m = test_acc_pattern.search(line)
            if m:
                test_mean_acc, test_std = m.groups()

            # e.g. "[Time] reduce: 507.70 s"
            m = reduce_time_pattern.search(line)
            if m:
                reduce_time = m.group(1)

    # Store results so we can sort them later
    parsed_logs.append({
        "logfile"       : logfile,
        "dataset"       : dataset,
        "method"        : method,
        "si"            : si,
        "test_mean_acc" : test_mean_acc,
        "test_std"      : test_std,
        "reduce_time"   : reduce_time,
    })

# 3) Sort by dataset, method, and numeric SI (1 < 1+2 < 1+2+3 < ...).
#    We'll parse SI into a list of ints for correct ordering.
parsed_logs.sort(key=lambda x: (
    x["dataset"] or "",             # handle None gracefully
    x["method"] or "",
    parse_si(x["si"] or "")         # convert "1+2+3" to [1,2,3]
))

# 4) Print the results in sorted order
for entry in parsed_logs:
    logfile       = entry["logfile"]
    dataset       = entry["dataset"]
    method        = entry["method"]
    si            = entry["si"]
    test_mean_acc = entry["test_mean_acc"]
    test_std      = entry["test_std"]
    reduce_time   = entry["reduce_time"]

    if dataset and method and si and test_mean_acc and test_std and reduce_time:
        # Format: "ogbn-products kcenter 1+2+3+4+5 39.80±1.12 507.70"
        print(f"{dataset} {method} {si} {test_mean_acc}±{test_std} {reduce_time}")
    else:
        # Something was missing
        print(f"{logfile} OOM")

