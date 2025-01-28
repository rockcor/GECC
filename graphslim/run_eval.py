import os
import sys
import time
import torch
import resource

if os.path.abspath("..") not in sys.path:
    sys.path.append(os.path.abspath(".."))

from graphslim.config import get_args
from graphslim.utils import seed_everything
from graphslim.dataset.loader import get_split
from graphslim.evaluation import Evaluator

if __name__ == "__main__":
    start_time = time.time()
    args = get_args()
    torch.cuda.reset_peak_memory_stats(device=None)
    start_cpu = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    seed_everything(args.seed)
    print(f"[Time] get_data: {time.time() - start_time:.2f} s")
    start_time = time.time()
    data = get_split(args, args.si)
    evaluator = Evaluator(args)
    if args.eval_whole:
        # evaluator = PropertyEvaluator(args)
        evaluator.evaluate(data, reduced=False, model_type="GCN")
        # evaluator.MIA_evaluate(data, reduced=False, model_type='GCN')
    else:
        # evaluator = PropertyEvaluator(data, args, reduced=True)
        # evaluator = PropertyEvaluator(args)
        evaluator.evaluate(data, reduced=True, model_type="GCN")
        # evaluator.MIA_evaluate(data, reduced=True, model_type='GCN')
    print(f"[Time] evaluate: {time.time() - start_time:.2f} s")
    # (2) Check peak CPU usage so far
    peak_cpu_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On Linux, ru_maxrss is in KB. On macOS, it's in bytes. Adjust if needed:
    peak_cpu_mb = peak_cpu_kb / 1024.0  # Linux
    # peak_cpu_mb = peak_cpu_kb / (1024.0 * 1024.0)  # macOS, if needed

    # (3) Check the peak GPU memory used (in bytes); convert to MB
    peak_gpu_bytes = torch.cuda.max_memory_allocated()
    peak_gpu_mb = peak_gpu_bytes / (1024.0 * 1024.0)

    # Print or log these values as desired
    print(f"Peak CPU Memory: {peak_cpu_mb:.2f} MB")
    print(f"Peak GPU Memory: {peak_gpu_mb:.2f} MB")
