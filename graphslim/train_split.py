import os
import resource
import time
import torch
import sys

if os.path.abspath("..") not in sys.path:
    sys.path.append(os.path.abspath(".."))

from graphslim.config import get_args
from graphslim.dataset.loader import get_dataset, split_dataset, TransAndInd, get_split
from graphslim.evaluation import *
from graphslim.sparsification import *
from graphslim.condensation import *
from graphslim.coarsening import *
from graphslim.utils import to_camel_case, seed_everything

if __name__ == "__main__":
    args = get_args()
    start_time = time.time()
    torch.cuda.reset_peak_memory_stats(device=None)
    start_cpu = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    seed_everything(args.seed)
    graph = get_split(args, args.si)
    print(f"[Time] get_data: {time.time() - start_time:.2f} s")
    start_time = time.time()

    # if args.attack is not None:
    #    data = attack(graph, args)
    if args.method == "kcenter" and not args.aggpreprocess:
        agent = KCenter(
            setting=args.setting,
            reduction_rate=args.reduction_rate,
            data=graph,
            args=args,
        )
    elif args.method == "kcenter" and args.aggpreprocess:
        agent = KCenterAgg(setting=args.setting, data=graph, args=args)
    elif args.method == "herding" and not args.aggpreprocess:
        agent = Herding(setting=args.setting, data=graph, args=args)
    elif args.method == "herding" and args.aggpreprocess:
        agent = HerdingAgg(setting=args.setting, data=graph, args=args)
    elif args.method == "random":
        agent = Random(setting=args.setting, data=graph, args=args)
    elif args.method == "cent_p":
        agent = CentP(setting=args.setting, data=graph, args=args)
    elif args.method == "cent_d":
        agent = CentD(setting=args.setting, data=graph, args=args)
    elif args.method == "simgc":
        agent = SimGC(setting=args.setting, data=graph, args=args)
    elif args.method == "gcond":
        agent = GCond(setting=args.setting, data=graph, args=args)
    elif args.method == "doscond":
        agent = DosCond(setting=args.setting, data=graph, args=args)
    elif args.method in ["doscondx"]:
        agent = DosCondX(setting=args.setting, data=graph, args=args)
    elif args.method in ["gcondx"]:
        agent = GCondX(setting=args.setting, data=graph, args=args)
    elif args.method == "sfgc":
        agent = SFGC(setting=args.setting, data=graph, args=args)
    elif args.method == "sgdd":
        agent = SGDD(setting=args.setting, data=graph, args=args)
    elif args.method == "gcsntk":
        agent = GCSNTK(setting=args.setting, data=graph, args=args)
    elif args.method == "msgc":
        agent = MSGC(setting=args.setting, data=graph, args=args)
    elif args.method == "geom":
        agent = GEOM(setting=args.setting, data=graph, args=args)
    elif args.method == "vng":
        agent = VNG(setting=args.setting, data=graph, args=args)
    elif args.method == "clustering" and not args.aggpreprocess:
        agent = Cluster(setting=args.setting, data=graph, args=args)
    elif args.method == "clustering" and args.aggpreprocess:
        agent = ClusterAgg(setting=args.setting, data=graph, args=args)
    elif args.method == "eca":
        agent = ECA(setting=args.setting, data=graph, args=args)
    elif args.method == "averaging":
        agent = Average(setting=args.setting, data=graph, args=args)
    elif args.method == "gcdm":
        agent = GCDM(setting=args.setting, data=graph, args=args)
    elif args.method == "gcdmx":
        agent = GCDMX(setting=args.setting, data=graph, args=args)
    elif args.method == "gdem":
        agent = GDEM(setting=args.setting, data=graph, args=args)
    elif args.method == "cadm":
        agent = CADM(setting=args.setting, data=graph, args=args)
    else:
        agent = eval(to_camel_case(args.method))(
            setting=args.setting, data=graph, args=args
        )
    reduced_graph = agent.reduce(graph, verbose=args.verbose)
    print(f"[Time] reduce: {time.time() - start_time:.2f} s")
    start_time = time.time()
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

    if args.method in [
        "variation_edges",
        "variation_neighborhoods",
        "vng",
        "heavy_edge",
        "algebraic_JC",
        "affinity_GS",
        "kron",
    ]:
        if args.setting == "trans":
            print(
                "real reduction rate",
                reduced_graph.feat_syn.shape[0] / graph.x.shape[0] * 100,
                "%",
            )
        else:
            print(
                "real reduction rate",
                reduced_graph.feat_syn.shape[0] / sum(graph.train_mask).item() * 100,
                "%",
            )
    evaluator = Evaluator(args)
    res_mean, res_std = evaluator.evaluate(
        reduced_graph, model_type=args.final_eval_model
    )
    print(f"[Time] evaluation: {time.time() - start_time:.2f} s")
