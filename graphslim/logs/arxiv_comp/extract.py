import os
import re
import csv
import glob


def parse_log(log_text):
    """
    Parse a single log entry to extract:
      - method name: eca/gcond/gcondx
      - split string: e.g., si1+2+3+4+5
      - reduce_time: float
      - test_acc: float
    """
    # 1) Extract method
    method_match = re.search(
        r"/checkpoints/reduced_graph/(eca|gcond|gcondx)/", log_text
    )
    method_name = method_match.group(1) if method_match else "unknown"

    # 2) Extract split info, e.g. si1+2+3+4+5
    split_match = re.search(r"/si([\d\+\-]+)(?=/)", log_text)
    split_info = f"si{split_match.group(1)}" if split_match else "unknown"

    # 3) Extract reduce time, e.g., [Time] reduce: 7.21 s
    reduce_match = re.search(r"\[Time\]\s+reduce:\s+([\d\.]+)\s+s", log_text)
    reduce_time = float(reduce_match.group(1)) if reduce_match else 0.0

    # 4) Extract test accuracy, e.g., "Test Mean Accuracy: 65.67"
    acc_match = re.search(r"Test Mean Accuracy:\s+([\d\.]+)", log_text)
    test_acc = float(acc_match.group(1)) if acc_match else 0.0

    return {
        "method": method_name,
        "split": split_info,
        "reduce_time": reduce_time,
        "test_acc": test_acc,
    }


def parse_all_logs(log_dir_pattern):
    """
    Parse all log files matching a pattern (e.g., "../logs/*.txt").
    Returns a list of dict records.
    """
    data_records = []
    for file_path in glob.glob(log_dir_pattern):
        with open(file_path, "r") as f:
            log_text = f.read()
            record = parse_log(log_text)
            # If method is 'unknown', skip or handle differently
            data_records.append(record)
    return data_records


def save_to_csv_per_method(data_records, output_dir="parsed_csv"):
    """
    Group records by `method` and save each to a separate CSV file.
    CSV columns: split, reduce_time, test_acc
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Group by method
    from collections import defaultdict

    grouped = defaultdict(list)
    for rec in data_records:
        grouped[rec["method"]].append(rec)

    # Write each group to CSV
    for method_name, records in grouped.items():
        csv_path = os.path.join(output_dir, f"{method_name}.csv")
        with open(csv_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["split", "reduce_time", "test_acc"])  # header
            for r in records:
                writer.writerow([r["split"], r["reduce_time"], r["test_acc"]])
        print(f"Saved CSV for method '{method_name}' at: {csv_path}")


if __name__ == "__main__":
    # 1. Parse logs
    logs_data = parse_all_logs("*.log")  # adapt to your actual path/pattern

    # 2. Save to CSV per method
    print(logs_data)
    save_to_csv_per_method(logs_data, output_dir="parsed_csv")
