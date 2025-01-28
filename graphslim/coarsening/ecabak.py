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
        Reduces the data by aggregating features using a pre-convolution step and clustering.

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
        # pygdata = Data(
        #     x=data.x,
        #     edge_index=data.edge_index,
        #     y=data.y,
        #     train_mask=data.train_mask,
        #     val_mask=data.val_mask,
        #     test_mask=data.test_mask
        #     # Include any other attributes if needed
        # )
        start_total = args.timer() if hasattr(args, "timer") else 0

        # We assume data.feat_train is the full feature matrix (N x d),
        # and data.adj_train is the full adjacency of shape (N, N).
        global_adj = data.adj_train
        feat_all = data.feat_train
        y_train = data.labels_train

        alpha = args.agg_alpha
        beta = args.agg_beta
        gamma = args.agg_gamma

        # Suppose "nclass" is the total number of classes
        nclass = data.nclass

        # x_train is the full aggregated feature if you want it:
        #   but we will do partial aggregation inside increments
        # x_train = final_feat_agg overall? (We will skip this global approach
        # and do partial below.)

        class_sizes = []
        for c in range(nclass):
            class_sizes.append((y_train == c).sum().item())
        min_count = min(args.evolve_time, min(class_sizes))

        args.logger.info(
            f"Minimum class size: {min_count}. Splitting into {min_count} increments."
        )

        # Build the increments for each class
        increments = {c: [] for c in range(nclass)}
        for c in range(nclass):
            # Indices of nodes for class c
            c_idx_global = torch.where(y_train == c)[0]  # shape (#samples_c,)

            # Convert to CPU numpy if you prefer to manipulate indices easily
            c_idx_global_np = c_idx_global.cpu().numpy()

            n_samples_c = c_idx_global_np.shape[0]
            x_c = feat_all[c_idx_global]  # The features for these node indices

            part_size = n_samples_c // min_count
            remainder = n_samples_c % min_count

            start_idx = 0
            for i in range(min_count):
                end_idx = start_idx + part_size + (1 if i < remainder else 0)

                # The subset of c_idx_global for this increment
                sub_indices = c_idx_global_np[start_idx:end_idx]
                increments[c].append(sub_indices)

                start_idx = end_idx

        # Keep track of partial results if needed
        partial_results = {c: [] for c in range(nclass)}

        # Outer loop over increments
        for i in trange(min_count, desc="Increments"):
            for c in range(nclass):
                # node_indices for this increment (for class c)
                sub_nodes = increments[c][i]  # array of node IDs

                if len(sub_nodes) == 0:
                    continue  # no data for this class in this increment

                # 1) Build sub-adjacency for these sub_nodes
                sub_adj = prepare_subgraph_adj(global_adj, sub_nodes)

                # 2) Normalize => first hop
                first_hop = normalize_adj_tensor(sub_adj, sparse=False)

                # 3) second hop = first_hop @ first_hop
                second_hop = first_hop @ first_hop

                # 4) Build aggregated feature.
                #    Need sub_feat_agg_hop0 => the base features for sub_nodes
                sub_feat_agg_hop0 = feat_all[sub_nodes]

                #    sub_feat_agg_hop1 => first_hop * sub_feat_agg_hop0
                #    but must interpret "first_hop * sub_feat_agg_hop0" carefully:
                #    shape: (len(sub_nodes), len(sub_nodes)) @ (len(sub_nodes), d) -> (len(sub_nodes), d)
                sub_feat_agg_hop1 = first_hop @ sub_feat_agg_hop0

                #    sub_feat_agg_hop2 => second_hop * sub_feat_agg_hop0
                sub_feat_agg_hop2 = second_hop @ sub_feat_agg_hop0

                final_feat_agg_i = (
                    alpha * sub_feat_agg_hop1
                    + beta * sub_feat_agg_hop2
                    + gamma * sub_feat_agg_hop0
                )

                # Store or process final_feat_agg_i as desired. For example, store in partial_results:
                partial_results[c].append(final_feat_agg_i)

                args.logger.info(
                    f"Increment {i}, class {c}: sub_nodes={len(sub_nodes)}, final_feat_agg_i shape={final_feat_agg_i.shape}"
                )

            # After processing all classes for this increment, you might combine results,
            # run clustering, or do other logic. We'll leave that to you.

        end_total = args.timer() if hasattr(args, "timer") else 0
        args.logger.info(
            f"================Finished incremental adjacency in {end_total - start_total:.2f} seconds================="
        )

        return partial_results


def prepare_subgraph_adj(global_adj, node_indices):
    """
    Extract the sub-adjacency matrix from the global adjacency for the given node indices.
    global_adj: (N, N) adjacency for the entire graph
    node_indices: list or tensor of shape (#sub_nodes,) specifying which nodes
    returns: sub_adj of shape (#sub_nodes, #sub_nodes)
    """
    # If using dense adjacency:
    sub_adj = global_adj[node_indices][:, node_indices].clone()

    # If using sparse adjacency, you'd do something like:
    # sub_adj = global_adj[node_indices][:, node_indices].coalesce()

    return sub_adj


def perform_balance_evolve_clusteringjk(
    x_c_current,  # numpy array of shape (#points, d)
    y_syn,  # Not used in this snippet, but left for future expansions
    c,  # class label (unused in this snippet, but you can log it if needed)
    n_c,  # desired number of clusters
    x_syn_c,  # previous centroids (Tensor or None)
    args,
    data,
):
    """
    Incremental K-means with possible mismatch between old centroids and new desired cluster count.
    - x_c_current: cumulative data for class c (numpy array)
    - n_c: number of clusters for class c
    - x_syn_c: previous centroids (None if first increment)
      If x_syn_c is provided but has fewer or more rows than n_c, we handle it by adding or removing centroids.
    - returns updated x_syn_c (shape: [n_c, d])
    """
    device = args.device
    x_c_torch = torch.tensor(x_c_current, dtype=torch.float32, device=device)

    # For reproducibility
    with torch.random.fork_rng():
        torch.manual_seed(args.seed)

    if x_syn_c is None:
        # No old centroids: just initialize n_c centroids at random
        if x_c_torch.size(0) < n_c:
            raise ValueError(
                f"Not enough data to pick {n_c} distinct centroids for class {c}."
            )
        rand_indices = torch.randperm(x_c_torch.size(0))[:n_c]
        centers = x_c_torch[rand_indices].clone()

    else:
        # We have old centroids. Let's see if their count matches n_c.
        old_count = x_syn_c.shape[0]
        if old_count == n_c:
            # Perfect match
            centers = x_syn_c.clone()
        elif old_count < n_c:
            # Need more centroids: inherit old, add new random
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
            # old_count > n_c
            # We have more old centroids than needed. We'll do a naive merge:
            # Option A: just keep the first n_c
            # Option B: more sophisticated merging of old centroids (e.g., cluster them).
            centers = x_syn_c[:n_c].clone()
            # Alternatively, you might do a quick k-means on x_syn_c with n_c clusters to "merge" them:
            # centers = merge_old_centroids(x_syn_c, n_c)

    # --- Step 2: Standard K-means ---
    num_iters = 100
    for _ in range(num_iters):
        # Compute distance from each point to each center
        diff = x_c_torch.unsqueeze(1) - centers.unsqueeze(0)  # [#points, n_c, d]
        dist = (diff**2).sum(dim=2)  # [#points, n_c]

        assignments = dist.argmin(dim=1)  # [#points]

        # Update each cluster center
        for j in range(n_c):
            mask = assignments == j
            if mask.sum() > 0:
                centers[j] = x_c_torch[mask].mean(dim=0)

    return centers
