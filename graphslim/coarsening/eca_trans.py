from collections import Counter
from timeit import default_timer as timer
import torch.optim as optim


import numpy as np
import torch
from sklearn.cluster import BisectingKMeans
from sklearn.cluster import MiniBatchKMeans
from torch_scatter import scatter_mean
from torch_scatter import scatter_add
from torch_geometric.data import Data


from graphslim.coarsening.coarsening_base import Coarsen
from graphslim.dataset.utils import save_reduced
from graphslim.evaluation.utils import verbose_time_memory

from torch_sparse import matmul
from torch_geometric.loader import (
    NeighborSampler,
    GraphSAINTRandomWalkSampler,
    GraphSAINTSampler,
)
from graphslim.utils import normalize_adj_tensor, to_tensor
from tqdm import trange

import skfuzzy as fuzz


class ECA(Coarsen):
    """
    ClusteringAgg is a variant of Clustering, which clustering aggregated features instead of original features.
    A structure-free coarsening method that also serves as initialization for condensation methods.
    Outputs synthesized features (`feat_syn`) and labels (`label_syn`).

    Parameters
    ----------
    setting : str
        Configuration setting.
    data : object
        Data object containing the graph and feature information.
    args : object
        Arguments containing various settings for the coarsening process.
    **kwargs : dict, optional
        Additional keyword arguments.
    """

    @verbose_time_memory
    def reduce(self, data, verbose=True, save=True):
        """
        Reduces the data by aggregating features using a pre-convolution step and clustering,
        evolving over increments.

        Parameters
        ----------
        data : object
            The data to be reduced.
        verbose : bool, optional
            If True, prints verbose output. Defaults to True.
        save : bool, optional
            If True, saves the reduced data. Defaults to True.

        Returns
        -------
        object
            The reduced data with synthesized features and labels.
        """
        args = self.args
        device = torch.device(args.device)
        start_total = timer()

        ####################################################
        # 1) Pre-aggregate features depending on the setting
        ####################################################

        if args.setting == "trans":
            # Example: For large datasets, we do neighbor sampling to get
            # final aggregated features for each node in the graph.
            if args.dataset in ["ogbn-products"]:
                data.feat_full = data.feat_full.to(device)

                # final_feat_agg: aggregated features for the entire graph
                num_nodes, feature_dim = data.feat_full.size()
                final_feat_agg = torch.zeros((num_nodes, feature_dim), device=device)

                train_loader = NeighborSampler(
                    edge_index=data.edge_index,
                    sizes=[15, 10],  # e.g., #neighbors for 1-hop and 2-hop
                    batch_size=1024,
                    shuffle=True,
                    num_workers=4,
                )

                alpha = args.agg_alpha
                beta = args.agg_beta
                gamma = args.agg_gamma

                for batch_size, n_id, adjs in train_loader:
                    adjs = [adj.to(device) for adj in adjs]
                    first_hop_adj, second_hop_adj = adjs[0], adjs[1]

                    # 0-hop features
                    feat_agg_hop0 = data.feat_full[n_id]

                    # 1-hop features
                    row, col = first_hop_adj.edge_index
                    feat_agg_hop1 = scatter_add(
                        feat_agg_hop0[row], col, dim=0, dim_size=feat_agg_hop0.size(0)
                    )

                    # 2-hop features
                    row, col = second_hop_adj.edge_index
                    feat_agg_hop2 = scatter_add(
                        feat_agg_hop1[row], col, dim=0, dim_size=feat_agg_hop0.size(0)
                    )

                    # Combine with alpha, beta, gamma
                    feat_agg = (
                        alpha * feat_agg_hop1
                        + beta * feat_agg_hop2
                        + gamma * feat_agg_hop0
                    )
                    final_feat_agg[n_id] = feat_agg

            else:
                # Some other trans logic if not ogbn-products
                data.adj_fully = to_tensor(data.adj_full, device=args.device)
                data.first_hop = normalize_adj_tensor(data.adj_fully, sparse=True)
                data.second_hop = matmul(data.first_hop, data.first_hop)

                alpha = args.agg_alpha
                beta = args.agg_beta
                gamma = args.agg_gamma

                feat_agg_hop0 = to_tensor(data.feat_full, device=args.device)
                feat_agg_hop1 = matmul(data.first_hop, feat_agg_hop0).float()
                feat_agg_hop2 = matmul(data.second_hop, feat_agg_hop0).float()

                final_feat_agg = (
                    alpha * feat_agg_hop1 + beta * feat_agg_hop2 + gamma * feat_agg_hop0
                )

            if verbose:
                end_agg = timer()
                args.logger.info(
                    f"=== Finished trans PreAggregation in {end_agg - start_total:.2f} sec ==="
                )

        else:
            # For 'ind' setting, typically we do not do a full-graph aggregator in advance.
            # We'll do incremental aggregator after we read each class increment.
            final_feat_agg = None
            if verbose:
                args.logger.info("No global pre-aggregation needed for ind setting.")

        ###########################
        # 2) Prepare training data
        ###########################
        if hasattr(data, "labels_syn") and data.labels_syn is not None:
            # If we already have synthetic labels
            y_syn = data.labels_syn
            self.labels_train = data.labels_train
            y_train = data.labels_train
            data.n_classes = len(np.unique(y_syn))
            if verbose:
                print(f"#classes in training set: {data.n_classes}")
        else:
            # If we need to create them or read from data
            if verbose:
                print("start preparing select")
            y_syn, y_train = self.prepare_select(data, args)

        # For 'trans' setting, define x_train from the aggregated features of train_mask
        # For 'ind' setting, we might keep x_train = data.feat_train
        #   (or use final_feat_agg only if you prefer).
        if args.setting == "trans":
            x_train = final_feat_agg[data.train_mask]  # (N_train, d)
        else:
            x_train = data.feat_train  # (N_train, d)

        # Basic sanity checks
        y_train = data.labels_train
        data.nclass = (
            len(torch.unique(y_train)) if not hasattr(data, "nclass") else data.nclass
        )

        ######################################################
        # 3) Set up increments for each class (evolving phases)
        ######################################################
        class_sizes = []
        for c in range(data.nclass):
            class_sizes.append((y_train == c).sum().item())
        # The number of increments is the min of `args.evolve_time` and the smallest class size
        min_count = min(args.evolve_time, min(class_sizes))

        args.logger.info(
            f"Minimum class size: {min_count}. Splitting into {min_count} increments."
        )

        # For each class, split the indices that belong to that class into min_count parts
        # We'll store these in a dict: increments[c] -> list of index arrays
        increments = {c: [] for c in range(data.nclass)}
        for c in range(data.nclass):
            idx_c = (
                (y_train == c).nonzero(as_tuple=True)[0].cpu().numpy()
            )  # indices for class c
            np.random.shuffle(idx_c)

            part_size = len(idx_c) // min_count
            remainder = len(idx_c) % min_count

            start_idx = 0
            for i in range(min_count):
                end_idx = start_idx + part_size + (1 if i < remainder else 0)
                increments[c].append(idx_c[start_idx:end_idx])
                start_idx = end_idx

        # We'll track cumulative data per class
        cumulative_data = {c: [] for c in range(data.nclass)}
        centroids_per_class = {c: None for c in range(data.nclass)}

        # Synthetic data placeholders
        x_syn = torch.empty(0, data.feat_train.shape[1], device=device)
        y_syn_incremental = torch.empty(0, dtype=torch.long, device=device)

        base_seed = args.seed

        ##################################################################
        # 4) For each increment, cluster the newly added data for each class
        #    and update synthetic sets
        ##################################################################
        for i in trange(min_count, desc="Increments"):
            args.seed = base_seed + i

            # We'll accumulate newly found centroids (and labels) for this increment
            new_centroids_all = []
            new_labels_all = []

            for c in range(data.nclass):
                # Indices for this class at the current increment
                idx = increments[c][i]
                if len(idx) == 0:
                    # No new data for this class in this increment
                    continue

                if args.setting == "trans":
                    # For trans, we assume x_train is already aggregated.
                    # Just pick the features by indexing x_train with the offset "idx_in_train".
                    # But 'idx' here are the positions from the entire dataset. We must map them
                    # to the correct train_mask positions if needed, or store the mapping in 'increments[c][i]'.
                    # If your 'increments' are already relative to data.train_mask, you can index x_train directly.
                    # Otherwise, you need a mapping. Example below assumes 'idx' are relative to data.train_mask:

                    x_c_current = x_train[
                        idx
                    ]  # if 'idx' is already the local index in train_mask

                else:  # 'ind' setting
                    # We read the sub-graph for these idx and do alpha-beta-gamma aggregator
                    # (like a mini version of the aggregator from above).
                    # Example aggregator. Adjust to your adjacency slices.

                    # Suppose data.adj_train is shape [N_train, N_train].
                    sub_adj = data.adj_train[idx][:, idx].to(device)  # sub adjacency
                    sub_first_hop = normalize_adj_tensor(sub_adj, sparse=True)
                    sub_second_hop = matmul(sub_first_hop, sub_first_hop)

                    alpha, beta, gamma = args.agg_alpha, args.agg_beta, args.agg_gamma

                    # 0-hop
                    x_base = x_train[idx].to(device)  # shape (#sub_nodes, d)
                    # 1-hop
                    x_hop1 = sub_first_hop @ x_base
                    # 2-hop
                    x_hop2 = sub_second_hop @ x_base

                    x_agg = alpha * x_hop1 + beta * x_hop2 + gamma * x_base

                    x_c_current = x_agg

                # Add this batch to cumulative data for class c
                # We store them on CPU or as np array for simpler concatenation
                cumulative_data[c].append(x_c_current.cpu().numpy())
                # Merge everything to a single array for clustering
                x_c_merged = np.concatenate(cumulative_data[c], axis=0)

                # Number of clusters for class c is the total #points so far
                n_c = x_c_merged.shape[0]
                # Run K-means or your balancing method
                updated_centroids_c = perform_balance_evolve_clusteringjk(
                    x_c_current=x_c_merged,
                    y_syn=None,  # if not used in the snippet
                    c=c,
                    n_c=n_c,
                    x_syn_c=centroids_per_class[c],
                    args=args,
                    data=data,
                )

                if updated_centroids_c is None:
                    raise ValueError(
                        f"No centroids returned for class {c} at increment {i}"
                    )

                if updated_centroids_c.shape[0] != n_c:
                    raise ValueError(
                        f"Number of returned centroids {updated_centroids_c.shape[0]} != n_c={n_c} for class {c}."
                    )

                # Update memory of centroids
                centroids_per_class[c] = updated_centroids_c

                # Collect these new centroids (the entire set for c) and labels for c
                # Because at each increment, we re-cluster the entire "cumulative" data
                # so all n_c centroids for class c are "new" or updated.
                new_centroids_all.append(updated_centroids_c)
                new_labels_all.append(
                    torch.full((n_c,), c, dtype=torch.long, device=device)
                )

            # Combine newly computed centroids for all classes
            if len(new_centroids_all) > 0:
                new_centroids_all = torch.cat(new_centroids_all, dim=0)
                new_labels_all = torch.cat(new_labels_all, dim=0)

                # Now append these to the global x_syn
                x_syn = torch.cat([x_syn, new_centroids_all], dim=0)
                y_syn_incremental = torch.cat(
                    [y_syn_incremental, new_labels_all], dim=0
                )

                # Create adjacency for the synthetic set (identity or other structure)
                adj_syn = torch.eye(x_syn.shape[0], device=device)
                data.feat_syn = x_syn
                data.labels_syn = y_syn_incremental
                data.adj_syn = adj_syn

                # Optionally save intermediate results
                if save:
                    save_reduced(adj_syn, x_syn, y_syn_incremental, args)
                    self.intermediate_evaluation(best_val=0, loss_avg=0, save=False)
                    args.logger.info(f"Saved intermediate results after increment {i}")

        # Done with all increments
        end_total = timer()
        args.logger.info(
            f"=== Finished {args.clustering_method} in {end_total - start_total:.2f} sec ==="
        )

        return data

    def prepare_select(self, data, args):
        """
        Prepares and selects synthetic labels and features for coarsening.

        Parameters
        ----------
        data : object
            The data to be processed.
        args : object
            Arguments containing various settings for the coarsening process.

        Returns
        -------
        tuple
            A tuple containing:
            - labels_syn : ndarray
                Synthesized labels.
            - labels_train : tensor
                Training labels.
        """
        num_class_dict = {}
        syn_class_indices = {}
        labels_train = data.labels_train

        counter = Counter(data.labels_train.tolist())
        sorted_counter = sorted(counter.items(), key=lambda x: x[1])
        sum_ = 0
        labels_syn = []

        for ix, (c, num) in enumerate(sorted_counter):
            num_class_dict[c] = max(int(num * args.reduction_rate), 1)
            sum_ += num_class_dict[c]
            syn_class_indices[c] = [
                len(labels_syn),
                len(labels_syn) + num_class_dict[c],
            ]
            labels_syn += [c] * num_class_dict[c]

        labels_syn = np.array(labels_syn)

        return labels_syn, labels_train


def adjust_tensor_shape(tensor, target_shape):
    """Adjusts the shape of the tensor to match target_shape by padding or truncating."""
    if tensor.shape[0] < target_shape:
        padding = target_shape - tensor.shape[0]
        tensor = torch.cat([tensor, tensor[:padding]])
    elif tensor.shape[0] > target_shape:
        tensor = tensor[:target_shape]
    return tensor


def perform_balance_evolve_clusteringjk(
    x_c_current,  # numpy array of shape (#points, d)
    y_syn,  # Not used in this snippet, but left for future expansions
    c,  # class label (unused in snippet, but you can log it if needed)
    n_c,  # desired number of clusters
    x_syn_c,  # previous centroids (Tensor or None)
    args,
    data,
):
    """
    Incremental K-means with possible mismatch between old centroids and new desired cluster count.
    - x_c_current: cumulative data for class c (numpy array)
    - n_c: number of clusters for class c
    - x_syn_c: previous centroids (None if first increment).
      If x_syn_c is provided but has fewer/more rows than n_c, we handle it by adding or removing centroids.
    - returns updated x_syn_c (shape: [n_c, d])
    """
    device = torch.device(args.device)
    x_c_torch = torch.tensor(x_c_current, dtype=torch.float32, device=device)

    # For reproducibility
    with torch.random.fork_rng():
        torch.manual_seed(args.seed)

    # --- Step 1: Initialize or adapt old centroids ---
    if x_syn_c is None:
        # No old centroids: just pick n_c random distinct points
        if x_c_torch.size(0) < n_c:
            raise ValueError(
                f"Not enough data to pick {n_c} distinct centroids for class {c}."
            )
        rand_indices = torch.randperm(x_c_torch.size(0))[:n_c]
        centers = x_c_torch[rand_indices].clone()

    else:
        # We have old centroids x_syn_c
        old_count = x_syn_c.shape[0]
        if old_count == n_c:
            centers = x_syn_c.clone()
        elif old_count < n_c:
            # Need more centroids: keep old, add random
            centers = x_syn_c.clone()
            needed = n_c - old_count
            if x_c_torch.size(0) < needed:
                raise ValueError(
                    f"Not enough data to pick {needed} new centroids; have only {x_c_torch.size(0)} points."
                )
            rand_indices = torch.randperm(x_c_torch.size(0))[:needed]
            new_centers = x_c_torch[rand_indices].clone()
            centers = torch.cat([centers, new_centers], dim=0)
        else:
            # old_count > n_c -> too many old centroids; reduce them
            # Simple approach: keep the first n_c
            centers = x_syn_c[:n_c].clone()

    # --- Step 2: Standard K-means ---
    num_iters = 100
    for _ in range(num_iters):
        # Compute distance from each point to each center
        diff = x_c_torch.unsqueeze(1) - centers.unsqueeze(0)  # [points, n_c, d]
        dist = (diff**2).sum(dim=2)  # [points, n_c]

        assignments = dist.argmin(dim=1)  # [points]

        # Update each cluster center
        for j in range(n_c):
            mask = assignments == j
            if mask.sum() > 0:
                centers[j] = x_c_torch[mask].mean(dim=0)

    return centers
