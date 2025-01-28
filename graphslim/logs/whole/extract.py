import os
import re
import sys

# Define the directory containing the log files
LOG_DIR = "./"  # Update this path if your logs are in a different directory

# Regular expressions to extract required information
TEST_ACC_REGEX = re.compile(r"Test Mean Accuracy:\s*([\d.]+)\s*\+/-\s*[\d.]+")
TIME_REGEX = re.compile(r"\[Time\]\s+evaluate:\s*([\d.]+)\s*s")

def extract_info_from_log(log_path):
    """
    Extracts the test accuracy and evaluation time from a log file.

    Args:
        log_path (str): Path to the log file.

    Returns:
        tuple: (test_accuracy (float), time_divided_by_10 (float))
    """
    test_acc = None
    eval_time = None

    try:
        with open(log_path, 'r') as file:
            for line in file:
                # Search for Test Mean Accuracy
                if "Test Mean Accuracy" in line:
                    match = TEST_ACC_REGEX.search(line)
                    if match:
                        test_acc = float(match.group(1))

                # Search for Evaluation Time
                if "[Time] evaluate:" in line:
                    match = TIME_REGEX.search(line)
                    if match:
                        eval_time = float(match.group(1))

                # If both values are found, no need to continue reading
                if test_acc is not None and eval_time is not None:
                    break
    except Exception as e:
        print(f"Error reading {log_path}: {e}", file=sys.stderr)

    return test_acc, eval_time

def get_split_order(split_str):
    """
    Determines the order of the split based on the number of 'si' components.

    Args:
        split_str (str): The split string, e.g., 'si1+2+3'.

    Returns:
        int: The number of 'si' components. Higher means more components.
    """
    if split_str.startswith('si'):
        # Count the number of '+' and add 1
        return split_str.count('+') + 1
    else:
        # Assign a high number to unknown splits to place them at the end
        return float('inf')

def main():
    # List all .log files in the LOG_DIR
    try:
        log_files = [f for f in os.listdir(LOG_DIR) if f.endswith('.log')]
    except FileNotFoundError:
        print(f"Error: The directory '{LOG_DIR}' does not exist.", file=sys.stderr)
        return

    # Prepare a list to hold the output data
    output_data = []

    for log_file in log_files:
        log_path = os.path.join(LOG_DIR, log_file)
        
        # Extract dataset name and split from the filename
        # Assuming the filename format is <dataset>_<split>.log
        dataset_split_match = re.match(r"([a-zA-Z0-9\-]+)_([\d\+]+)\.log", log_file)
        if dataset_split_match:
            dataset = dataset_split_match.group(1)
            split = dataset_split_match.group(2)
        else:
            # Handle filenames that do not match the expected pattern
            dataset_split_match = re.match(r"([a-zA-Z0-9\-]+)_unknown\.log", log_file)
            if dataset_split_match:
                dataset = dataset_split_match.group(1)
                split = "unknown"
            else:
                dataset = "unknown"
                split = "unknown"

        # Extract test accuracy and evaluation time
        test_acc, eval_time = extract_info_from_log(log_path)

        # Handle cases where the values are not found
        if test_acc is None:
            test_acc = 0.0  # or you can choose to skip or mark as NaN
        if eval_time is None:
            eval_time_div_10 = 0.0
        else:
            eval_time_div_10 = eval_time / 10.0

        # Append the data as a tuple
        output_data.append((dataset, split, test_acc, eval_time_div_10))

    # Define a sorted order for splits based on the number of 'si' components
    # 'si1' < 'si1+2' < 'si1+2+3' < ... < 'si1+2+3+4+5'
    # Unknown splits will be placed at the end
    output_data_sorted = sorted(
        output_data,
        key=lambda x: (
            x[0].lower(),          # Sort by dataset name (case-insensitive)
            get_split_order(x[1])  # Then sort by split order
        ),
	reverse=True
    )

    # Print the results with space separation: dataset test_acc time_div_10
    for data in output_data_sorted:
        print(f"{data[0]} {data[2]} {data[3]}")

if __name__ == "__main__":
    main()

