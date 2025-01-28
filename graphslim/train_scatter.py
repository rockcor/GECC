import os
import resource
import time
import torch
import sys

import numpy as np

if os.path.abspath("..") not in sys.path:
    sys.path.append(os.path.abspath(".."))

from graphslim.config import get_args
from graphslim.dataset.loader import get_dataset, split_dataset, TransAndInd, get_split
from graphslim.evaluation import *
from graphslim.sparsification import *
from graphslim.condensation import *
from graphslim.coarsening import *
from graphslim.utils import (
    to_camel_case,
    seed_everything,
    to_tensor,
    normalize_adj_tensor,
)
from torch_sparse import matmul

if __name__ == "__main__":
    args = get_args()

    seed_everything(args.seed)
    graph = get_split(args, args.si)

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
    data = graph
    data.adj_fully = to_tensor(data.adj_full, device=args.device)
    data.first_hop = normalize_adj_tensor(data.adj_fully, sparse=True)
    feat_agg_hop0 = to_tensor(data.feat_full, device=args.device)
    feat_agg_hop1 = matmul(data.first_hop, feat_agg_hop0).float()
    feat_agg_hop2 = matmul(data.first_hop, feat_agg_hop1).float().cpu().numpy()
    scatter_features = feat_agg_hop2[data.train_mask]
    reduced_graph = agent.reduce(graph, verbose=args.verbose)
    scatter_features = reduced_graph.feat_train.cpu().numpy()
    # scatter_features = data.feat_train.cpu().numpy()
    filename = f"{args.dataset}_0hop.npy"
    np.save(filename, scatter_features)
