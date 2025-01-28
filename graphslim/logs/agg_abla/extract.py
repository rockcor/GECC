#!/usr/bin/env python3
import re
import glob
import os

# ------------------------------------------------------------------------------
# 1) Compile Regex Patterns
# ------------------------------------------------------------------------------
dataset_pat = re.compile(r"'dataset':\s*'([^']+)'")
method_pat  = re.compile(r"'method':\s*'([^']+)'")
si_pat      = re.compile(r"'si':\s*'([^']+)'")

alpha_pat   = re.compile(r"'agg_alpha':\s*([\d.]+)")
beta_pat    = re.compile(r"'agg_beta':\s*([\d.]+)")
gamma_pat   = re.compile(r"'agg_gamma':\s*([\d.]+)")

reduce_time_pat = re.compile(r"\[Time\] reduce:\s+([\d.]+)\s*s")
eval_time_pat   = re.compile(r"\[Time\] evaluation:\s+([\d.]+)\s*s")

val_acc_pat  = re.compile(r"Val Mean Accuracy:\s+([\d.]+)\s*\+/-\s*([\d.]+)")
test_acc_pat = re.compile(r"Test Mean Accuracy:\s+([\d.]+)\s*\+/-\s*([\d.]+)")

# ------------------------------------------------------------------------------
# 2) Helper to parse "SI" strings like "1+2+3+4" into a list of ints for sorting
# ------------------------------------------------------------------------------
def parse_si(si_str):
    # e.g. "1+2+3+4" -> [1,2,3,4]
    try:
        return list(map(int, si_str.split("+")))
    except ValueError:
        return []

# ------------------------------------------------------------------------------
# 3) Process each .log file
# ------------------------------------------------------------------------------
results = []

for logfile in sorted(glob.glob("*.log")):
    dataset     = None
    method      = None
    si          = None
    alpha       = None
    beta        = None
    gamma       = None
    reduce_time = None
    eval_time   = None
    val_mean    = None
    val_std     = None
    test_mean   = None
    test_std    = None

    with open(logfile, "r") as f:
        # We read line by line and attempt to match.
        # The top dictionary lines might appear across multiple lines.
        for line in f:
            # 1) Parse dictionary fields
            m = dataset_pat.search(line)
            if m:
                dataset = m.group(1)

            m = method_pat.search(line)
            if m:
                method = m.group(1)

            m = si_pat.search(line)
            if m:
                si = m.group(1)

            m = alpha_pat.search(line)
            if m:
                alpha = m.group(1)

            m = beta_pat.search(line)
            if m:
                beta = m.group(1)

            m = gamma_pat.search(line)
            if m:
                gamma = m.group(1)

            # 2) Times
            m = reduce_time_pat.search(line)
            if m:
                reduce_time = m.group(1)

            m = eval_time_pat.search(line)
            if m:
                eval_time = m.group(1)

            # 3) Val/Test Mean Accuracy
            m = val_acc_pat.search(line)
            if m:
                val_mean, val_std = m.groups()

            m = test_acc_pat.search(line)
            if m:
                test_mean, test_std = m.groups()

    # Collect results
    results.append({
        "file": logfile,
        "dataset": dataset,
        "method": method,
        "si": si,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "reduce_time": reduce_time,
        "eval_time": eval_time,
        "val_mean": val_mean,
        "val_std": val_std,
        "test_mean": test_mean,
        "test_std": test_std,
    })

# ------------------------------------------------------------------------------
# 4) Sort by dataset -> method -> numeric(SI)
# ------------------------------------------------------------------------------
results.sort(key=lambda r: (
    r["dataset"] or "",
    r["method"] or "",
    parse_si(r["si"] or "")
))

# ------------------------------------------------------------------------------
# 5) Print the results
#    Adjust the output format as you prefer.
# ------------------------------------------------------------------------------
for r in results:
    if (r["dataset"] and r["method"] and r["si"]
        and r["alpha"] and r["beta"] and r["gamma"]
        and r["reduce_time"] and r["test_mean"] and r["test_std"]):
        print(
            f"{r['dataset']} {r['method']} si {r['si']} "
            f"val {r['val_mean']}±{r['val_std']} "
            f"test {r['test_mean']}±{r['test_std']} "
        )
    else:
        # If important fields are missing, let’s just note it
        print(f"{r['file']}: Missing info")

