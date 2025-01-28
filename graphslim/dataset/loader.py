import json
import os.path as osp
import os
import pickle
from tqdm import tqdm
from collections import defaultdict
from typing import Union, List
from functools import reduce
import operator

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from ogb.nodeproppred import PygNodePropPredDataset
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from torch_geometric.datasets import (
    Planetoid,
    Coauthor,
    CitationFull,
    Amazon,
    Flickr,
    Reddit2,
)
from torch_geometric.loader import NeighborSampler
from torch_geometric.utils import to_undirected, add_self_loops
from torch_geometric.data import Data
from torch_sparse import SparseTensor
from dgl.data import FraudDataset
import shutil

from graphslim.dataset.convertor import ei2csr, csr2ei, from_dgl
from graphslim.dataset.utils import splits
from graphslim.utils import (
    index_to_mask,
    to_tensor,
    mask_to_index,
    normalize_adj_tensor,
)


def get_dataset(name="cora", args=None, load_path="../../data"):
    path = osp.join(load_path)
    # Create a dictionary that maps standard names to normalized names
    standard_names = [
        "flickr",
        "reddit",
        "dblp",
        "cora_ml",
        "physics",
        "cs",
        "cora",
        "citeseer",
        "pubmed",
        "photo",
        "computers",
        "ogbn-products",
        "ogbn-proteins",
        "ogbn-papers100m",
        "ogbn-arxiv",
        "yelp",
        "amazon",
    ]
    normalized_names = [
        name.lower().replace("-", "").replace("_", "") for name in standard_names
    ]
    name_dict = dict(zip(normalized_names, standard_names))

    # Normalize the name input
    normalized_name = name.lower().replace("-", "").replace("_", "")

    if normalized_name in name_dict:
        name = name_dict[normalized_name]  # Transfer to standard name
        if name in ["flickr"]:
            dataset = Flickr(root=path + "/flickr")
        elif name in ["reddit"]:
            dataset = Reddit2(root=path + "/reddit")
        elif name in ["dblp", "cora_ml", "cora_full", "citeseer_full"]:
            dataset = CitationFull(root=path, name=name)
        elif name in ["physics", "cs"]:
            dataset = Coauthor(root=path, name=name)
        elif name in ["cora", "citeseer", "pubmed"]:
            dataset = Planetoid(root=path, name=name)
        elif name in ["photo", "computers"]:
            dataset = Amazon(root=path, name=name)
        elif name in ["ogbn-arxiv"]:
            dataset = DataGraphSAINT(root=path, dataset=name)
            dataset.num_classes = 40
        elif name in [
            "ogbn-products",
            "ogbn-proteins",
            "ogbn-papers100m",
            "ogbn-arxiv",
        ]:
            dataset = PygNodePropPredDataset(name, root=path)
            ogb_splits = dataset.get_idx_split()
        elif name in ["yelp", "amazon"]:
            # dataset = pickle.load(open(f'{path}/{args.dataset}.dat', 'rb'))
            # dataset.num_classes = 2
            dataset = FraudDataset(name, raw_dir=path)
            dataset = from_dgl(dataset[0], name=name, hetero=False)  # dgl2pyg
    else:
        raise ValueError("Dataset name not recognized.")

    try:
        data = dataset[0]

    except:
        data = dataset

    # pyg2TransAndInd: add splits
    #
    if name in [
        "ogbn-products",
        "ogbn-proteins",
        "ogbn-papers100m",
    ]:
        data.train_mask = index_to_mask(ogb_splits["train"], data.num_nodes)
        data.val_mask = index_to_mask(ogb_splits["valid"], data.num_nodes)
        data.test_mask = index_to_mask(ogb_splits["test"], data.num_nodes)
        data.y = data.y.view(-1)

    data = splits(data, args.split)

    if not hasattr(data, "idx_train"):
        raise ValueError("split train error")

    data = TransAndInd(data, name, args.pre_norm)

    try:
        data.nclass = dataset.num_classes
    except:
        data.nclass = data.num_classes

    print("train nodes num:", sum(data.train_mask).item())
    print("val nodes num:", sum(data.val_mask).item())
    print("test nodes num:", sum(data.test_mask).item())
    print("total nodes num:", data.x.shape[0])
    return data


def split_dataset(
    data, args, n_splits=5, out_dir="../checkpoints/evolve", verbose=True
):
    """
    Splits the dataset into multiple class-balanced splits based on the training mask.

    Each split will contain approximately `train_mask.sum() // n_splits` nodes,
    distributed evenly across classes with at least one node per class.

    Parameters
    ----------
    data : TransAndInd
        The data object containing graph information.
    args : object
        Configuration and arguments. Should have at least:
            - args.dataset (str)
            - args.seed (int)
            - args.setting ('trans' or 'ind')
    n_splits : int
        Number of splits to create. Default is 5.
    out_dir : str
        Directory to save the splits. Default is '../checkpoints/evolve'.
    verbose : bool
        If True, prints verbose output. Default is True.
    """
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    dataset_name = args.dataset
    split_base_dir = os.path.join(out_dir, dataset_name)
    if not os.path.exists(split_base_dir):
        os.makedirs(split_base_dir)

    # Ensure data.labels_full is set
    if not hasattr(data, "labels_full") or data.labels_full is None:
        if hasattr(data, "y") and data.y is not None:
            data.labels_full = data.y
        elif hasattr(data, "labels") and data.labels is not None:
            data.labels_full = data.labels
        else:
            raise AttributeError(
                "data.labels_full is not set and cannot be inferred from data."
            )

    y_train = data.labels_train.cpu().numpy()
    train_indices = data.idx_train.cpu().numpy()
    nclass = y_train.max() + 1

    total_train_nodes = train_indices.size
    desired_per_split = total_train_nodes // n_splits

    if desired_per_split < nclass:
        raise ValueError(
            f"Desired per split ({desired_per_split}) is less than number of classes ({nclass}). "
            "Increase train nodes or decrease number of splits."
        )

    # Initialize list of splits
    splits = [[] for _ in range(n_splits)]

    # For reproducibility
    np.random.seed(args.seed)

    # Organize train indices per class
    class_to_indices = defaultdict(list)
    for idx in train_indices:
        class_label = data.labels_full[idx].item()
        class_to_indices[class_label].append(idx)

    # Determine desired number per class per split
    desired_per_class_per_split = {}
    for c in range(nclass):
        total_class_nodes = len(class_to_indices[c])
        per_split = total_class_nodes // n_splits
        remainder = total_class_nodes % n_splits
        # Distribute the remainder one by one to the first 'remainder' splits
        counts = [
            per_split + 1 if i < remainder else per_split for i in range(n_splits)
        ]
        desired_per_class_per_split[c] = counts

    # Assign nodes to splits
    for c in range(nclass):
        indices = class_to_indices[c]
        np.random.shuffle(indices)
        split_counts = desired_per_class_per_split[c]
        start = 0
        for s in range(n_splits):
            count = split_counts[s]
            if count > 0:
                splits[s].extend(indices[start : start + count])
                start += count

    # Verify that total nodes per split are approximately desired_per_split
    for s in range(n_splits):
        if len(splits[s]) != desired_per_split and s < n_splits - 1:
            print(
                f"Warning: Split {s + 1} has {len(splits[s])} nodes, expected {desired_per_split}."
            )
        # The last split may have more if total_train_nodes is not divisible by n_splits
        elif s == n_splits - 1 and len(splits[s]) < desired_per_split:
            remaining = desired_per_split - len(splits[s])
            # Assign remaining nodes from other splits
            for other_s in range(n_splits):
                if len(splits[other_s]) > desired_per_split:
                    move_nodes = splits[other_s][-remaining:]
                    splits[s].extend(move_nodes)
                    splits[other_s] = splits[other_s][:-remaining]
                    break

    # Save each split
    for split_idx, split_nodes in enumerate(tqdm(splits, desc="Saving Splits"), 1):
        split_dir = os.path.join(split_base_dir, f"split_{split_idx}")
        os.makedirs(split_dir, exist_ok=True)

        if args.setting == "trans":
            # Create a new train_mask for this split
            train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
            train_mask[split_nodes] = True

            # Assign labels_train, labels_val, labels_test
            # data.labels_train = data.labels_full[train_mask]
            # data.labels_val = data.labels_full[data.val_mask]
            # data.labels_test = data.labels_full[data.test_mask]

            # Save the masks
            torch.save(train_mask, os.path.join(split_dir, "train_mask.pt"))
            torch.save(data.val_mask, os.path.join(split_dir, "val_mask.pt"))
            torch.save(data.test_mask, os.path.join(split_dir, "test_mask.pt"))

            if verbose:
                print(
                    f"[Split {split_idx}] Saved {len(split_nodes)} nodes to {split_dir}."
                )

            print(f"train_nodes num in split: {train_mask.sum()}")

        elif args.setting == "ind":
            # Save the subgraph
            torch.save(split_nodes, os.path.join(split_dir, "subgraph.pt"))

            if verbose:
                print(
                    f"[Split {split_idx}] Saved subgraph with {len(split_nodes)} nodes to {split_dir}."
                )

            print(f"train_nodes num in split: {len(split_nodes)}")

        else:
            raise ValueError("Invalid setting. Choose 'trans' or 'ind'.")

    if verbose:
        print("All splits saved successfully.")


def get_split(args, split_idx: Union[int, str], out_dir="../checkpoints/evolve"):
    """
    Loads a specific split or accumulated splits of the dataset.

    Parameters
    ----------
    args : object
        Configuration and arguments. Should have at least:
            - args.dataset (str)
            - args.setting ('trans' or 'ind')
    split_idx : int or str
        Index of the split to load (1-based indexing) or a string representing multiple splits (e.g., "1+2").
    out_dir : str, optional
        Directory where splits are saved. Default is '../checkpoints/evolve'.

    Returns
    -------
    data : object
        The loaded and combined data object for the specified split(s).
    """
    dataset_name = args.dataset
    data = None  # Initialize data

    # Handle single or multiple splits
    if isinstance(split_idx, str) and "+" in split_idx:
        split_indices = [int(idx.strip()) for idx in split_idx.split("+")]
    else:
        split_indices = [int(split_idx)]

    split_dirs = [
        os.path.join(out_dir, dataset_name, f"split_{idx}") for idx in split_indices
    ]

    # Verify all split directories exist
    for sd in split_dirs:
        if not os.path.exists(sd):
            raise FileNotFoundError(f"Split directory {sd} does not exist.")

    print(f"Loading data from splits: {', '.join(split_dirs)}")
    data = copy_data_structure(args)

    if args.setting == "trans":
        # Initialize masks
        combined_train_mask = None
        combined_val_mask = None
        combined_test_mask = None

        for sd in split_dirs:
            # Load masks
            train_mask = torch.load(os.path.join(sd, "train_mask.pt"))
            val_mask = torch.load(os.path.join(sd, "val_mask.pt"))
            test_mask = torch.load(os.path.join(sd, "test_mask.pt"))

            # Combine masks using logical OR
            combined_train_mask = (
                train_mask
                if combined_train_mask is None
                else (combined_train_mask | train_mask)
            )
            combined_val_mask = (
                val_mask
                if combined_val_mask is None
                else (combined_val_mask | val_mask)
            )
            combined_test_mask = (
                test_mask
                if combined_test_mask is None
                else (combined_test_mask | test_mask)
            )

        # Create a copy of the original data structure from the first split

        # Apply combined masks
        data.train_mask = combined_train_mask
        data.val_mask = combined_val_mask
        data.test_mask = combined_test_mask
        data.idx_train = mask_to_index(combined_train_mask, data.num_nodes)
        data.feat_train = data.feat_full[combined_train_mask]

        # Ensure labels_full is not None
        if hasattr(data, "labels_full") and data.labels_full is not None:
            data.labels_train = data.labels_full[combined_train_mask]
            data.labels_val = data.labels_full[combined_val_mask]
            data.labels_test = data.labels_full[combined_test_mask]
        else:
            raise AttributeError(
                "data.labels_full is None. Ensure it is properly initialized."
            )

        print(f"train_nodes num in split: {combined_train_mask.sum()}")
        print(f"val_nodes num in split: {combined_val_mask.sum()}")
        print(f"test_nodes num in split: {combined_test_mask.sum()}")

    elif args.setting == "ind":
        # Load all subgraphs
        split_nodes = []
        for sd in split_dirs:
            subgraph_path = os.path.join(sd, "subgraph.pt")
            if not os.path.exists(subgraph_path):
                raise FileNotFoundError(
                    f"Subgraph file {subgraph_path} does not exist."
                )
            idx_train = np.array(torch.load(subgraph_path))
            split_nodes.append(idx_train)
        # Extract subgraph for this split
        split_nodes = np.concatenate(split_nodes, axis=0)
        data.adj_train = data.adj_full[np.ix_(split_nodes, split_nodes)]
        data.labels_train = data.labels_full[split_nodes].view(-1)
        data.feat_train = data.feat_full[split_nodes]
        data.idx_train = split_nodes
        data.num_nodes = (
            data.labels_train.shape[0]
            + data.labels_val.shape[0]
            + data.labels_test.shape[0]
        )

        # Create a data object similar to the transductive setting

        print(
            f"Merged inductive subgraphs into a single graph with {data.num_nodes} nodes."
        )

    else:
        raise ValueError("Invalid setting. Choose 'trans' or 'ind'.")

    return data


#


def copy_data_structure(args):
    """
    Copies the structure of the original data object.

    Parameters
    ----------
    args : object
        Configuration and arguments.
    split_dir : str
        Directory where the split is saved.

    Returns
    -------
    data : object
        A new data object with updated masks.
    """
    # This function needs to be implemented based on your data structure.
    # Here's a placeholder example assuming you're using PyG Data.

    # Load the original dataset
    original_data = get_dataset(name=args.dataset, args=args)

    # Create a deep copy
    import copy

    data = copy.deepcopy(original_data)

    return data


class TransAndInd:
    def __init__(self, data, dataset, norm=True):
        self.class_dict = (
            None  # sample the training data per class when initializing synthetic graph
        )
        self.samplers = None
        self.class_dict2 = None  # sample from the same class when training
        self.sparse_adj = None
        self.adj_full = None
        self.feat_full = None
        self.labels_full = None
        self.num_nodes = data.num_nodes
        self.train_mask, self.val_mask, self.test_mask = (
            data.train_mask,
            data.val_mask,
            data.test_mask,
        )
        self.pyg_saint(data)
        if dataset in ["flickr", "reddit", "ogbn-arxiv"]:
            self.edge_index = to_undirected(self.edge_index, self.num_nodes)
            feat_train = self.x[data.idx_train]
            scaler = StandardScaler()
            scaler.fit(feat_train)
            self.feat_full = scaler.transform(self.x)
            self.feat_full = torch.from_numpy(self.feat_full).float()
        if norm and dataset in ["cora", "citeseer", "pubmed"]:
            self.feat_full = F.normalize(self.feat_full, p=1, dim=1)
        self.idx_train, self.idx_val, self.idx_test = (
            data.idx_train,
            data.idx_val,
            data.idx_test,
        )
        # self.nclass = max(self.labels_full).item() + 1

        self.adj_train = self.adj_full[np.ix_(self.idx_train, self.idx_train)]
        self.adj_val = self.adj_full[np.ix_(self.idx_val, self.idx_val)]
        self.adj_test = self.adj_full[np.ix_(self.idx_test, self.idx_test)]

        self.labels_train = self.labels_full[self.idx_train]
        self.labels_val = self.labels_full[self.idx_val]
        self.labels_test = self.labels_full[self.idx_test]

        self.feat_train = self.feat_full[self.idx_train]
        self.feat_val = self.feat_full[self.idx_val]
        self.feat_test = self.feat_full[self.idx_test]

    def to(self, device):
        """Move data to the specified device."""
        self.feat_full = self.feat_full.to(device)
        self.labels_full = self.labels_full.to(device)
        self.x = self.x.to(device)
        self.y = self.y.to(device)
        self.edge_index = self.edge_index.to(device)

        self.feat_train = self.feat_train.to(device)
        self.feat_val = self.feat_val.to(device)
        self.feat_test = self.feat_test.to(device)

        # self.labels_train = self.labels_train.to(device)
        # self.labels_val = self.labels_val.to(device)
        # self.labels_test = self.labels_test.to(device)

        return self

    def pyg_saint(self, data):
        # reference type
        # pyg format use x,y,edge_index
        if hasattr(data, "x"):
            self.x = data.x
            self.y = data.y
            self.feat_full = data.x
            self.labels_full = data.y
            self.adj_full = ei2csr(data.edge_index, data.x.shape[0])
            self.edge_index = data.edge_index
            self.sparse_adj = SparseTensor.from_edge_index(data.edge_index)
        # saint format use feat,labels,adj
        elif hasattr(data, "feat_full"):
            self.adj_full = data.adj_full
            self.feat_full = data.feat_full
            self.labels_full = data.labels_full
            self.edge_index = csr2ei(data.adj_full)
            self.sparse_adj = SparseTensor.from_edge_index(self.edge_index)
            self.x = data.feat_full
            self.y = data.labels_full
        return data

    def retrieve_class(self, c, num=256):
        # change the initialization strategy here
        if self.class_dict is None:
            self.class_dict = {}
            for i in range(self.nclass):
                self.class_dict["class_%s" % i] = self.labels_train == i
        idx = np.arange(len(self.labels_train))
        idx = idx[self.class_dict["class_%s" % c]]
        return np.random.permutation(idx)[:num]

    def retrieve_class_sampler(self, c, adj, args, num=256):
        if self.class_dict2 is None:
            self.class_dict2 = {}
            for i in range(self.nclass):
                if args.setting == "trans":
                    idx = self.idx_train[self.labels_train == i]
                else:
                    idx = np.arange(len(self.labels_train))[self.labels_train == i]
                self.class_dict2[i] = idx

        if args.nlayers == 1:
            sizes = [15]
        if args.nlayers == 2:
            if args.dataset in ["reddit", "flickr"]:
                sizes = [15, 8]
            else:
                sizes = [10, 5]
            # sizes = [-1, -1]
        if args.nlayers == 3:
            sizes = [15, 10, 5]
        if args.nlayers == 4:
            sizes = [15, 10, 5, 5]
        if args.nlayers == 5:
            sizes = [15, 10, 5, 5, 5]

        if self.samplers is None:
            self.samplers = []
            for i in range(self.nclass):
                node_idx = torch.LongTensor(self.class_dict2[i])
                self.samplers.append(
                    NeighborSampler(
                        adj,
                        node_idx=node_idx,
                        sizes=sizes,
                        batch_size=num,
                        num_workers=8,
                        return_e_id=False,
                        num_nodes=adj.size(0),
                        shuffle=True,
                    )
                )
        batch = np.random.permutation(self.class_dict2[c])[:num]
        out = self.samplers[c].sample(batch.astype(np.int64))
        return out

    def reset(self):
        self.samplers = None
        self.class_dict2 = None
        self.labels_syn, self.feat_syn, self.adj_syn = None, None, None


class LargeDataLoader(nn.Module):
    def __init__(
        self, name="Flickr", split="train", batch_size=200, split_method="kmeans"
    ):
        super(LargeDataLoader, self).__init__()
        path = osp.join("../../data")
        if name in ["ogbn-arxiv"]:
            dataset = DataGraphSAINT(root=path, dataset=name)
            dataset.num_classes = 40
            data = dataset[0]
            self.n, self.dim = data.feat_full.shape
            labels = data.labels_full
            features = to_tensor(data.feat_full)
            edge_index = csr2ei(data.adj_full)
            values = torch.ones(edge_index.shape[1])
            Adj = torch.sparse_coo_tensor(
                edge_index, values, torch.Size([self.n, self.n])
            )
            sparse_eye = torch.sparse_coo_tensor(
                torch.arange(self.n).repeat(2, 1), torch.ones(self.n), (self.n, self.n)
            )
            self.Adj = Adj + sparse_eye

            features = self.normalize_data(features)
            features = self.GCF(self.Adj, features, k=1)

            self.split_idx = torch.tensor(data.idx_train)
            self.n_split = len(self.split_idx)
            self.k = torch.round(torch.tensor(self.n_split / batch_size)).to(torch.int)
            self.split_feat = features[self.split_idx]
            self.split_label = labels[self.split_idx]

            self.split_method = split_method
            self.n_classes = dataset.num_classes
        else:
            if name == "flickr":
                from torch_geometric.datasets import Flickr as DataSet
            elif name == "reddit":
                from torch_geometric.datasets import Reddit2 as DataSet

            Dataset = DataSet(root=path + f"/{name}")
            self.n, self.dim = Dataset[0].x.shape
            mask = split + "_mask"
            features = Dataset[0].x
            labels = Dataset[0].y
            edge_index = Dataset[0].edge_index

            values = torch.ones(edge_index.shape[1])
            Adj = torch.sparse_coo_tensor(
                edge_index, values, torch.Size([self.n, self.n])
            )
            sparse_eye = torch.sparse_coo_tensor(
                torch.arange(self.n).repeat(2, 1), torch.ones(self.n), (self.n, self.n)
            )
            self.Adj = Adj + sparse_eye
            features = self.normalize_data(features)
            # features      = self.GCF(self.Adj, features, k=2)
            self.split_idx = torch.where(Dataset[0][mask])[0]
            self.n_split = len(self.split_idx)
            self.k = torch.round(torch.tensor(self.n_split / batch_size)).to(torch.int)

            # Masked Adjacency Matrix
            optor_index = torch.cat(
                (
                    self.split_idx.reshape(1, self.n_split),
                    torch.tensor(range(self.n_split)).reshape(1, self.n_split),
                ),
                dim=0,
            )
            optor_value = torch.ones(self.n_split)
            optor_shape = torch.Size([self.n, self.n_split])
            optor = torch.sparse_coo_tensor(optor_index, optor_value, optor_shape)
            self.Adj_mask = torch.sparse.mm(torch.sparse.mm(optor.t(), self.Adj), optor)
            self.split_feat = features[self.split_idx]
            # self.split_feat   = self.GCF(self.Adj_mask, self.split_feat, k = 2)

            self.split_label = labels[self.split_idx]
            self.split_method = split_method
            self.n_classes = Dataset.num_classes

    def normalize_data(self, data):
        """
        normalize data
        parameters:
            data: torch.Tensor, data need to be normalized
        return:
            torch.Tensor, normalized data
        """
        mean = data.mean(dim=0)
        std = data.std(dim=0)
        std[std == 0] = 1
        normalized_data = (data - mean) / std
        return normalized_data

    def GCF(self, adj, x, k=2):
        """
        Graph convolution filter
        parameters:
            adj: torch.Tensor, adjacency matrix, must be self-looped
            x: torch.Tensor, features
            k: int, number of hops
        return:
            torch.Tensor, filtered features
        """
        n = adj.shape[0]
        ind = torch.tensor(range(n)).repeat(2, 1)
        adj = adj + torch.sparse_coo_tensor(ind, torch.ones(n), (n, n))

        D = torch.pow(torch.sparse.sum(adj, 1).to_dense(), -0.5)
        D = torch.sparse_coo_tensor(ind, D, (n, n))

        filter = torch.sparse.mm(torch.sparse.mm(D, adj), D)
        for i in range(k):
            x = torch.sparse.mm(filter, x)
        return x

    def properties(self):
        return self.k, self.n_split, self.n_classes, self.dim, self.n

    def split_batch(self):
        """
        split data into batches
        parameters:
            split_method: str, method to split data, default is 'kmeans'
        """
        if self.split_method == "kmeans":
            kmeans = KMeans(n_clusters=self.k.item(), n_init=10)
            kmeans.fit(self.split_feat.numpy())
            self.batch_labels = kmeans.predict(self.split_feat.numpy())

    def getitem(self, idx):
        """
        对于给定的 idx 输出对应的 node_features, labels, sub Ajacency matrix
        """
        # idx   = [idx]
        n_idx = len(idx)
        idx_raw = self.split_idx[idx]
        feat = self.split_feat[idx]
        label = self.split_label[idx]
        # idx   = idx.tolist()

        optor_index = torch.cat(
            (idx_raw.reshape(1, n_idx), torch.tensor(range(n_idx)).reshape(1, n_idx)),
            dim=0,
        )
        optor_value = torch.ones(n_idx)
        optor_shape = torch.Size([self.n, n_idx])
        optor = torch.sparse_coo_tensor(optor_index, optor_value, optor_shape)
        sub_A = torch.sparse.mm(torch.sparse.mm(optor.t(), self.Adj), optor)

        return (feat, label, sub_A)

    def get_batch(self, i):
        idx = torch.where(torch.tensor(self.batch_labels) == i)[0]
        batch_i = self.getitem(idx)
        return batch_i


class OgbDataLoader(nn.Module):
    def __init__(
        self,
        dataset_name="ogbn-arxiv",
        split="train",
        batch_size=5000,
        split_method="kmeans",
    ):
        super(OgbDataLoader, self).__init__()


class DataGraphSAINT:
    """datasets used in GraphSAINT paper"""

    def __init__(self, root, dataset, **kwargs):
        import gdown

        dataset_str = root + "/" + dataset + "/raw/"
        if not osp.exists(dataset_str):
            os.makedirs(dataset_str)
            print("Downloading dataset")
            url = "https://drive.google.com/drive/folders/1VDobXR5KqKoov6WhYXFMwH4rN0FMnVOa"  # Change this to your actual file ID
            downloaded_folder = gdown.download_folder(
                url=url, output=dataset_str, quiet=False
            )
            if downloaded_folder and osp.isdir(downloaded_folder):
                for filename in os.listdir(downloaded_folder):
                    file_path = osp.join(downloaded_folder, filename)
                    shutil.move(file_path, dataset_str)

                shutil.rmtree(downloaded_folder)

        if dataset == "ogbn-arxiv":
            self.adj_full = sp.load_npz(dataset_str + "adj_full.npz")
            self.adj_full = self.adj_full + self.adj_full.T
            self.adj_full[self.adj_full > 1] = 1

        self.num_nodes = self.adj_full.shape[0]

        role = json.load(open(dataset_str + "role.json", "r"))
        self.idx_train = role["tr"]
        self.idx_test = role["te"]
        self.idx_val = role["va"]
        self.train_mask = index_to_mask(self.idx_train, self.num_nodes)
        self.test_mask = index_to_mask(self.idx_test, self.num_nodes)
        self.val_mask = index_to_mask(self.idx_val, self.num_nodes)

        self.feat_full = np.load(dataset_str + "feats.npy")
        # ---- normalize feat ----

        class_map = json.load(open(dataset_str + "class_map.json", "r"))
        self.labels_full = to_tensor(label=self.process_labels(class_map))

    def process_labels(self, class_map):
        """
        setup vertex property map for output classests
        """
        num_vertices = self.num_nodes
        if isinstance(list(class_map.values())[0], list):
            num_classes = len(list(class_map.values())[0])
            self.nclass = num_classes
            class_arr = np.zeros((num_vertices, num_classes))
            for k, v in class_map.items():
                class_arr[int(k)] = v
        else:
            class_arr = np.zeros(num_vertices, dtype=np.int64)
            for k, v in class_map.items():
                class_arr[int(k)] = v
            class_arr = class_arr - class_arr.min()
            self.nclass = max(class_arr) + 1
        return class_arr

    def get(self, idx):
        return self

    def __getitem__(self, idx):
        return self.get(idx)
