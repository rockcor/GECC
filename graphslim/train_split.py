import os
import time
import torch
import sys
import resource
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter("ignore", category=UserWarning)

if os.path.abspath("..") not in sys.path:
    sys.path.append(os.path.abspath(".."))

from graphslim.config import get_args
from graphslim.dataset.split_tool import get_split
from graphslim.evaluation import *
from graphslim.condensation import *
from graphslim.sparsification import *
from graphslim.coarsening import *
from graphslim.utils import to_camel_case, seed_everything
from graphslim.dataset.loader import remove_class0_nodes_and_clusters

if __name__ == "__main__":
    args = get_args()
    start_time = time.time()
    #  torch.cuda.reset_peak_memory_stats()
    #  start_cpu = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    seed_everything(args.seed)
    graph = get_split(args, args.si, realworld=args.realworld)
    print(f"[Time] get_data: {time.time() - start_time:.2f} s")
    start_time = time.time()

    # if args.attack is not None:
    #    data = attack(graph, args)
    if args.method == "kcenter" and not args.agg:
        agent = KCenter(
            setting=args.setting,
            reduction_rate=args.reduction_rate,
            data=graph,
            args=args,
        )
    elif args.method == "kcenter" and args.agg:
        agent = KCenterAgg(setting=args.setting, data=graph, args=args)
    elif args.method == "herding" and not args.agg:
        agent = Herding(setting=args.setting, data=graph, args=args)
    elif args.method == "herding" and args.agg:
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
    elif args.method == "clustering" and not args.agg:
        agent = Cluster(setting=args.setting, data=graph, args=args)
    elif args.method == "clustering" and args.agg:
        agent = ClusterAgg(setting=args.setting, data=graph, args=args)
    elif args.method == "gecc":
        agent = GECC(setting=args.setting, data=graph, args=args)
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
    
    # Apply class 0 node and cluster removal if requested
    if hasattr(args, 'remove_class0') and args.remove_class0:
        threshold = 0.2  # Default threshold
        if hasattr(args, 'removal_threshold'):
            threshold = args.removal_threshold
        print(f"Applying class 0 node and cluster removal with threshold {threshold}")
        reduced_graph = remove_class0_nodes_and_clusters(reduced_graph, threshold=threshold)
   # (2) Check peak CPU usage so far
    #  peak_cpu_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    #  peak_cpu_mb = peak_cpu_kb / 1024.0  # Linux
    #  peak_cpu_mb = peak_cpu_kb / (1024.0 * 1024.0)  # macOS, if needed
#
    #  peak_gpu_bytes = torch.cuda.max_memory_allocated()
    #  peak_gpu_mb = peak_gpu_bytes / (1024.0 * 1024.0)
#
    #  print(f"Peak CPU Memory: {peak_cpu_mb:.2f} MB")
    #  print(f"Peak GPU Memory: {peak_gpu_mb:.2f} MB")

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
