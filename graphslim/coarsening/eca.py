import os
import torch
import numpy as np
from torch_geometric.loader import NeighborSampler
from torch_geometric.utils import to_undirected, subgraph
from torch_geometric.data import Data
from torch_sparse import SparseTensor, matmul
from collections import Counter
from tqdm import trange
from timeit import default_timer as timer
from torch_scatter import scatter_add
from graphslim.utils import to_tensor, normalize_adj_tensor
from graphslim.dataset.utils import save_reduced, load_reduced, get_previous_split
import torch.nn.functional as F
from graphslim.coarsening import Coarsen


class ECA(Coarsen):
    """
    ECA (Evolving Clustering Aggregation) is a variant of Coarsen that performs
    clustering on aggregated features for both transductive and inductive settings.
    It outputs synthesized features (`feat_syn`) and labels (`label_syn`).
    """

    def reduce(self, data, verbose=True, save=True):
        """
        Reduces the data by aggregating features using a pre-convolution step and clustering.

        Parameters
        ----------
        data : TransAndInd
            The data to be reduced.
        verbose : bool, optional
            If True, prints verbose output. Defaults to True.
        save : bool, optional
            If True, saves the reduced data. Defaults to True.

        Returns
        -------
        TransAndInd
            The reduced data with synthesized features and labels.
        """
        args = self.args
        device = torch.device(args.device)
        start_total = timer()
        alpha, beta, gamma = args.agg_alpha, args.agg_beta, args.agg_gamma

        ####################################################
        # 1) Pre-aggregate features depending on the setting
        ####################################################

        if args.setting == "trans":
            if args.dataset in ["ogbn-products"]:
                # Move full feature matrix to GPU
                data.feat_full = data.feat_full.to(device)

                # Initialize aggregated feature tensor
                num_nodes, feature_dim = data.feat_full.size()
                final_feat_agg = torch.zeros((num_nodes, feature_dim), device=device)

                # Initialize NeighborSampler
                train_loader = NeighborSampler(
                    edge_index=data.edge_index,
                    sizes=[15, 10],  # Number of neighbors for each hop
                    batch_size=1024,
                    shuffle=True,
                    num_workers=4,
                )

                # Aggregate features using NeighborSampler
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

                    # Combine features with weights
                    feat_agg = (
                        alpha * feat_agg_hop1
                        + beta * feat_agg_hop2
                        + gamma * feat_agg_hop0
                    )
                    final_feat_agg[n_id] = feat_agg

            else:
                # Other transductive datasets
                data.adj_fully = to_tensor(data.adj_full, device=args.device)
                data.first_hop = normalize_adj_tensor(data.adj_fully, sparse=True)

                feat_agg_hop0 = to_tensor(data.feat_full, device=device)
                feat_agg_hop1 = matmul(data.first_hop, feat_agg_hop0).float()
                feat_agg_hop2 = matmul(data.first_hop, feat_agg_hop1).float()

                final_feat_agg = (
                    alpha * feat_agg_hop1 + beta * feat_agg_hop2 + gamma * feat_agg_hop0
                )

            if verbose:
                end_agg = timer()
                args.logger.info(
                    f"=== Finished trans PreAggregation in {end_agg - start_total:.2f} sec ==="
                )

        else:
            # Inductive setting requires local aggregation on the subgraph
            # This assumes that data.feat_train and data.adj_train are already the subgraph's features and adjacency
            data.feat_train = data.feat_train.to(device)
            data.adj_train = to_tensor(data.adj_train, device=device)

            data.first_hop = normalize_adj_tensor(data.adj_train, sparse=True)

            feat_agg_hop0 = to_tensor(data.feat_train, device=device)
            feat_agg_hop1 = matmul(data.first_hop, feat_agg_hop0).float()
            feat_agg_hop2 = matmul(data.first_hop, feat_agg_hop1).float()
            # feat_agg_hop3 = matmul(data.first_hop, feat_agg_hop2).float()

            # Initialize aggregated feature tensor for subgraph
            num_nodes_sub, feature_dim = data.feat_train.size()
            final_feat_agg = torch.zeros((num_nodes_sub, feature_dim), device=device)

            # 1-hop features
            # Combine features with weights
            final_feat_agg = (
                alpha * feat_agg_hop1 + beta * feat_agg_hop2 + gamma * feat_agg_hop0
            )

        if verbose:
            end_agg = timer()
            args.logger.info(
                f"=== Finished ind PreAggregation in {end_agg - start_total:.2f} sec ==="
            )

        ###########################
        # 2) Prepare training data
        ###########################
        if hasattr(data, "labels_syn") and data.labels_syn is not None:
            # Existing synthetic labels
            y_syn = data.labels_syn
            self.labels_train = data.labels_train
            y_train = data.labels_train
            data.n_classes = len(np.unique(y_syn))
            if verbose:
                print(f"#classes in training set: {data.n_classes}")
        else:
            # Prepare synthetic labels
            if verbose:
                print("Start preparing select")
            y_syn, y_train = self.prepare_select(data, args)

        # Define training features based on setting
        if args.setting == "trans":
            x_train = final_feat_agg[data.train_mask]  # (N_train, d)
        else:
            x_train = final_feat_agg  # (N_train_sub, d)

        # Basic sanity checks
        y_train = data.labels_train
        data.nclass = (
            len(torch.unique(y_train)) if not hasattr(data, "nclass") else data.nclass
        )
        if verbose:
            print(x_train.shape)
            print(y_train.shape)

        ######################################################
        # 3) Perform Class-Balanced Clustering
        ######################################################
        # Initialize centroids storage

        if args.evolve and args.si !='1':
            # Attempt to derive the "previous" split index (e.g., from 1+2+3 to 1+2)
            current_si = args.si
            prev_si = get_previous_split(args.si)
            if prev_si is not None:
                args.si = prev_si
                _, pre_feat, pre_labels = load_reduced(args)

                # Build centroids_per_class from the previously reduced data
                print("Using previous centroids")
                centroids_per_class = {
                    c: pre_feat[pre_labels == c] for c in range(data.nclass)
                }
                args.si = current_si
        else:
            # If there's no previous split (e.g. si = "1"), nothing to load
            centroids_per_class = {c: None for c in range(data.nclass)}
        synthetic_features = []
        synthetic_labels = []

        for c in range(data.nclass):
            # Extract features for class c
            class_mask = y_train == c
            x_c = x_train[class_mask]

            if x_c.size(0) == 0:
                if verbose:
                    print(f"No samples for class {c}. Skipping.")
                continue

            # Determine number of clusters for class c
            # This can be a fixed number or based on some criteria
            # Here, we use a parameter `num_clusters_per_class`
            n_c = sum(y_syn == c)

            # Move to CPU and convert to numpy for clustering
            x_c_np = x_c.cpu().numpy()

            # Perform clustering
            # updated_centroids_c = perform_balance_evolve_clusteringjk(
            #     x_c_current=x_c_np,
            #     y_syn=None,  # Not used here
            #     c=c,
            #     n_c=n_c,
            #     x_syn_c=centroids_per_class[c],
            #     args=args,
            #     data=data,
            # )
            updated_centroids_c = perform_balance_evolve_clusteringjk(
                x_c_current=x_c_np,
                y_syn=y_syn,
                c=c,
                x_syn_c=centroids_per_class[c],
                args=args,
                n_c=n_c,
                epsilon=1e-6,
                max_iters=200,
            )

            if updated_centroids_c is None:
                raise ValueError(f"No centroids returned for class {c}.")

            if updated_centroids_c.shape[0] != n_c:
                raise ValueError(
                    f"Number of returned centroids {updated_centroids_c.shape[0]} != n_c={n_c} for class {c}."
                )

            # Update centroids storage
            centroids_per_class[c] = updated_centroids_c

            # Collect centroids and labels
            synthetic_features.append(updated_centroids_c.clone().detach())
            synthetic_labels.append(
                torch.full((n_c,), c, dtype=torch.long, device=device)
            )

        # Combine all synthetic features and labels
        if synthetic_features:
            x_syn = torch.cat(synthetic_features, dim=0)
            y_syn_incremental = torch.cat(synthetic_labels, dim=0)

            # Create adjacency for synthetic set (identity matrix)
            adj_syn = torch.eye(x_syn.shape[0], device=device)

            # Assign to data object
            data.feat_syn = x_syn
            data.labels_syn = y_syn_incremental
            data.adj_syn = adj_syn

            # Save reduced data if required
            if save:
                save_reduced(adj_syn, x_syn, y_syn_incremental, args)
                if verbose:
                    print(x_syn.shape, y_syn_incremental.shape, adj_syn.shape)
                # self.intermediate_evaluation(best_val=0, save=False)
                if verbose:
                    print("Saved synthetic data.")

        if verbose:
            end_total = timer()
            args.logger.info(
                f"=== Finished ECA Reduction in {end_total - start_total:.2f} sec ==="
            )

        return data

    def prepare_select(self, data, args):
        """
        Prepares and selects synthetic labels and features for coarsening.

        Parameters
        ----------
        data : TransAndInd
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

        from collections import Counter

        labels_train = data.labels_train.numpy()
        counter = Counter(labels_train.tolist())

        # Sort classes by their frequency (ascending)
        sorted_counter = sorted(counter.items(), key=lambda x: x[1])

        # Keep track of where each class will reside in labels_syn if needed
        syn_class_indices = {}

        # We'll create a list of arrays and then concatenate once,
        # which is more efficient than extending lists in every iteration.
        labels_syn_list = []

        pos = 0
        for c, freq in sorted_counter:
            # Compute how many instances of this label to keep
            count = max(int(freq * args.reduction_rate), 1)

            # Record the start and end indices for the current class
            syn_class_indices[c] = (pos, pos + count)

            # Create a NumPy array of repeated label c, append to list
            labels_syn_list.append(np.full(count, c, dtype=labels_train.dtype))

            # Update position
            pos += count

        # Concatenate all partial arrays into one final NumPy array
        labels_syn = np.concatenate(labels_syn_list)

        return labels_syn, data.labels_train


# def perform_balance_evolve_clusteringjk(
#     x_c_current: np.ndarray,  # New data for class c, shape (#points, d)
#     y_syn,  # Not used here, reserved for future expansions
#     c,  # Class label (unused here, can be used for logging)
#     x_syn_c,  # Previous centroids (Tensor) or None
#     args,
#     n_c: int,  # Number of clusters for class c
#     n_old=None,  # Membership counts (or other measure) for old centroids
#     alpha: float = 1,  # Sub-linear exponent for punishing large clusters
#     epsilon: float = 1e-5,  # Convergence threshold
#     max_iters: int = 100,  # Max iterations (stop if not converged)
# ) -> torch.Tensor:
#     """
#     Incremental (batch/streaming) clustering supporting Weighted K-Means and Fuzzy C-Means.
#
#     1) "Punish" large clusters:
#        - We use a sub-linear weighting function w = n_old^alpha for old centroids,
#          preventing very large clusters from dominating.
#
#     2) "Inherit" old centroids for efficiency:
#        - Old centroids are treated like single points with weight = w.
#        - Combine them with new data (weight=1 each) in one Weighted K-Means step.
#
#     3) Fuzzy or Hard Clustering:
#        - If args.fuzziness == 1.0 => Weighted K-Means
#        - If args.fuzziness > 1.0  => Fuzzy C-Means (not shown in detail here)
#
#     Args:
#       x_c_current (np.ndarray):  New data for class c, shape [#points, d].
#       y_syn:                     (Not used in this snippet, placeholder)
#       c:                         Class label (unused here, but can be used for logging).
#       x_syn_c (torch.Tensor):    Old centroids, shape [old_count, d], or None if none exist.
#       args:                      Contains device, seed, fuzziness, etc.
#       data:                      (Not used in this snippet)
#       n_c (int):                 Desired #clusters for class c.
#       n_old (torch.Tensor):      For each old centroid, how many points it represented (size = old_count).
#       alpha (float):             Exponent for sub-linear weighting, e.g. 0.5 => sqrt.
#       epsilon (float):           Convergence threshold for updates.
#       max_iters (int):           Max #iterations to avoid infinite loop.
#
#     Returns:
#       torch.Tensor of shape [n_c, d] with updated centroids.
#     """
#     device = torch.device(args.device)
#
#     # Convert new data to torch
#     x_c_torch = torch.tensor(x_c_current, dtype=torch.float32, device=device)
#
#     with torch.random.fork_rng():
#         # For reproducibility
#         torch.manual_seed(args.seed)
#
#         # -----------------------------------------------------------
#         # Step 1: Initialize or adapt old centroids
#         # -----------------------------------------------------------
#         if x_syn_c is None:
#             # No old centroids, pick n_c random distinct points from new data
#             if x_c_torch.size(0) < n_c:
#                 raise ValueError(
#                     f"Not enough data to pick {n_c} distinct centroids for class {c}."
#                 )
#
#             rand_indices = torch.randperm(x_c_torch.size(0))[:n_c]
#             centers = x_c_torch[rand_indices].clone()
#         else:
#             # We do have some old centroids
#             old_count = x_syn_c.size(0)
#
#             if old_count == n_c:
#                 # Exactly match the number of desired clusters
#                 centers = x_syn_c.clone()
#             elif old_count < n_c:
#                 # Need more centroids => keep old + sample random new
#                 centers = x_syn_c.clone()
#                 needed = n_c - old_count
#                 if x_c_torch.size(0) < needed:
#                     raise ValueError(
#                         f"Not enough data to pick {needed} new centroids;"
#                         f" have only {x_c_torch.size(0)} points."
#                     )
#                 rand_indices = torch.randperm(x_c_torch.size(0))[:needed]
#                 new_centers = x_c_torch[rand_indices].clone()
#                 centers = torch.cat([centers, new_centers], dim=0)
#             else:
#                 # Too many old centroids => truncate
#                 centers = x_syn_c[:n_c].clone()
#
#         # Ensure we indeed have n_c centers
#         n_c = centers.size(0)
#
#         # -----------------------------------------------------------
#         # Step 2: Weighted K-Means or Fuzzy C-Means
#         # -----------------------------------------------------------
#         if args.fuzziness == 1.0:
#             # -----------------------
#             # Weighted K-Means branch
#             # -----------------------
#             if x_syn_c is not None:
#                 # 2.1) Old centroids => weighted points with sub-linear weighting
#                 x_syn_c = x_syn_c.to(device)
#                 if n_old is None:
#                     n_old = torch.ones(n_c // 4 * 3)
#                 n_old = n_old.to(device, dtype=torch.float32)
#
#                 # E.g. w_i = (n_old[i])^alpha
#                 w_old = n_old.pow(alpha)
#
#                 # Combine old centroids + new points
#                 # X_comb: [old_count + new_count, d]
#                 X_comb = torch.cat([x_syn_c, x_c_torch], dim=0)
#                 # W_comb: weights
#                 W_comb = torch.cat(
#                     [w_old, torch.ones(x_c_torch.size(0), device=device)], dim=0
#                 )
#
#                 # We'll do iterative Weighted K-Means with n_c clusters
#                 for iteration in range(max_iters):
#                     # Distances [points, n_c]
#                     diff = X_comb.unsqueeze(1) - centers.unsqueeze(
#                         0
#                     )  # [points, n_c, d]
#                     dist = (diff**2).sum(dim=2)  # [points, n_c]
#
#                     # Hard assignment => nearest center
#                     assignments = dist.argmin(dim=1)  # [points]
#
#                     # Update each centroid j => weighted mean of assigned points
#                     new_centers = centers.clone()
#                     for j in range(n_c):
#                         mask = assignments == j
#                         if mask.any():
#                             wsum = W_comb[mask].sum()
#                             wsum_points = (
#                                 X_comb[mask] * W_comb[mask].unsqueeze(1)
#                             ).sum(dim=0)
#                             new_centers[j] = wsum_points / (wsum + 1e-12)
#                         else:
#                             # If no points assigned, re-initialize randomly
#                             idx = torch.randint(0, X_comb.size(0), (1,)).item()
#                             new_centers[j] = X_comb[idx]
#
#                     shift = (new_centers - centers).pow(2).sum().sqrt().item()
#                     centers = new_centers
#                     if shift < epsilon:
#                         print(f"Weighted K-Means converged at iteration {iteration}")
#                         break
#                 else:
#                     print(
#                         f"Weighted K-Means reached {max_iters} iterations without convergence."
#                     )
#             else:
#                 # 2.2) No n_old => standard K-Means
#                 for iteration in range(max_iters):
#                     # Compute distances from points to centers
#                     diff = x_c_torch.unsqueeze(1) - centers.unsqueeze(
#                         0
#                     )  # [points, n_c, d]
#                     dist = (diff**2).sum(dim=2)  # [points, n_c]
#
#                     # Assignments: hard assignments to the nearest centroid
#                     assignments = dist.argmin(dim=1)  # [points]
#
#                     # Update centroids
#                     new_centers = centers.clone()
#                     for j in range(n_c):
#                         mask = assignments == j
#                         if mask.sum() > 0:
#                             new_centers[j] = x_c_torch[mask].mean(dim=0)
#                         else:
#                             # Handle empty clusters by reinitializing to a random point
#                             new_centers[j] = x_c_torch[
#                                 torch.randint(0, x_c_torch.size(0), (1,)).item()
#                             ]
#
#                     # Check for convergence
#                     center_shift = (new_centers - centers).pow(2).sum().sqrt().item()
#                     centers = new_centers
#                     if center_shift < epsilon:
#                         print(f"K-Means converged at iteration {iteration}")
#                         break
#                 else:
#                     print(
#                         f"K-Means reached maximum iterations ({max_iters}) without full convergence."
#                     )
#
#         return centers


def perform_balance_evolve_clusteringjk(
    x_c_current: np.ndarray,  # numpy array of shape (#points, d)
    y_syn,  # Not used in this snippet, but left for future expansions
    c,  # class label (unused in snippet, but you can log it if needed)
    x_syn_c,
    # previous centroids (Tensor or None)
    args,
    n_c: int,  # number of clusters for class c
    epsilon: float = 1e-5,  # Convergence threshold
    max_iters: int = 100,  # Maximum number of iterations
) -> torch.Tensor:
    """
    Incremental Clustering with support for both K-Means and Fuzzy C-Means based on the fuzziness parameter.

    - x_c_current: Cumulative data for class c (numpy array of shape [#points, d])
    - y_syn: Not used in this snippet, but left for future expansions
    - c: Class label (unused in snippet, but can be used for logging)
    - x_syn_c: Previous centroids (Tensor or None). If provided but has a different number of centroids than n_c,
               it will be adjusted by adding or removing centroids.
    - args: Argument container with attributes 'device' and 'seed'.
    - data: Not used in this snippet
    - n_c: Number of clusters for class c
    - fuzziness: Fuzziness parameter m. If m=1.0, performs K-Means. If m > 1.0, performs Fuzzy C-Means.
    - epsilon: Convergence threshold for centroid/membership updates
    - max_iters: Maximum number of iterations to prevent infinite loops
    - returns: Updated centroids (Tensor of shape [n_c, d])
    """
    device = torch.device(args.device)
    x_c_torch = torch.tensor(x_c_current, dtype=torch.float32, device=device)

    # For reproducibility
    with torch.random.fork_rng():
        torch.manual_seed(args.seed)

        # --- Step 1: Initialize or adapt old centroids ---
        if x_syn_c is None:
            # No old centroids: pick n_c random distinct points
            if x_c_torch.size(0) < n_c:
                raise ValueError(
                    f"Not enough data to pick {n_c} distinct centroids for class {c}."
                )
            rand_indices = torch.randperm(x_c_torch.size(0))[:n_c]
            centers = x_c_torch[rand_indices].clone()
        else:
            # Existing centroids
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
                new_centers = incremental_kmeanspp_init(
                    new_data=x_c_torch,  # or x_c_torch[-4:], if you want only the last 4 points
                    old_centers=x_syn_c,  # your existing centroids
                    needed=needed,
                    device=device,
                )
                # rand_indices = torch.randperm(x_c_torch[-4:].size(0))[:needed]
                # new_centers = x_c_torch[-4:][rand_indices].clone()
                centers = torch.cat([centers, new_centers], dim=0)
            else:
                # Too many old centroids: reduce them
                centers = x_syn_c[:n_c].clone()

        n_c = centers.size(0)
        d = centers.size(1)

        # --- Step 2: Clustering ---
        if args.fuzziness == 1.0:
            # Perform K-Means
            num_iters = max_iters
            for iteration in range(num_iters):
                # Compute distances from points to centers
                diff = x_c_torch.unsqueeze(1) - centers.unsqueeze(0)  # [points, n_c, d]
                dist = (diff**2).sum(dim=2)  # [points, n_c]

                # Assignments: hard assignments to the nearest centroid
                assignments = dist.argmin(dim=1)  # [points]

                # Update centroids
                new_centers = centers.clone()
                for j in range(n_c):
                    mask = assignments == j
                    if mask.sum() > 0:
                        new_centers[j] = x_c_torch[mask].mean(dim=0)
                    else:
                        # Handle empty clusters by reinitializing to a random point
                        new_centers[j] = x_c_torch[
                            torch.randint(0, x_c_torch.size(0), (1,)).item()
                        ]

                # Check for convergence
                center_shift = (new_centers - centers).pow(2).sum().sqrt().item()
                centers = new_centers
                if center_shift < epsilon:
                    print(f"K-Means converged at iteration {iteration}")
                    break
            else:
                print(
                    f"K-Means reached maximum iterations ({max_iters}) without full convergence."
                )

        elif args.fuzziness > 1.0:
            # Perform Fuzzy C-Means
            m = args.fuzziness
            num_iters = max_iters

            # Initialize membership matrix U with random memberships
            U = torch.rand(x_c_torch.size(0), n_c, device=device)
            U = F.softmax(U, dim=1)  # Ensure sum_j U_ij = 1 for each i

            for iteration in range(num_iters):
                U_prev = U.clone()

                # Update centroids
                U_power = U**m  # [points, n_c]
                numerator = torch.matmul(U_power.t(), x_c_torch)  # [n_c, d]
                denominator = U_power.sum(dim=0).unsqueeze(1)  # [n_c, 1]
                new_centers = numerator / denominator  # [n_c, d]

                # Compute distances from points to new centers
                dist = torch.cdist(x_c_torch, new_centers, p=2)  # [points, n_c]
                dist = dist + 1e-10  # Avoid division by zero

                # Update membership matrix U
                exponent = 2 / (m - 1)
                inv_dist = 1.0 / dist  # [points, n_c]
                inv_dist_power = inv_dist**exponent  # [points, n_c]
                U = inv_dist_power / inv_dist_power.sum(
                    dim=1, keepdim=True
                )  # [points, n_c]

                # Check for convergence
                max_change = torch.abs(U - U_prev).max().item()
                if max_change < epsilon:
                    print(f"Fuzzy C-Means converged at iteration {iteration}")
                    centers = new_centers
                    break

                centers = new_centers

            else:
                print(
                    f"Fuzzy C-Means reached maximum iterations ({max_iters}) without full convergence."
                )

        else:
            raise ValueError("Fuzziness parameter must be >= 1.0")

        return centers


def incremental_kmeanspp_init(
    new_data: torch.Tensor, old_centers: torch.Tensor, needed: int, device: torch.device
) -> torch.Tensor:
    """
    Pick `needed` new centroids from `new_data` via an incremental kmeans++ approach,
    given already-existing `old_centers`.
    """
    # If nothing to pick, return empty
    if needed <= 0:
        return torch.empty(0, old_centers.size(1), device=device)

    # We'll store chosen new centers here
    chosen = []

    # Step A: Precompute distance from each point to the nearest *old* center
    # ------------------------------------------------------------------------
    if old_centers is not None and old_centers.size(0) > 0:
        # dist_to_old: [N, old_count]
        diff_old = new_data.unsqueeze(1) - old_centers.unsqueeze(0)
        dist_to_old = (diff_old**2).sum(dim=2)  # [N, old_count]
        # nearest_dist: [N]
        nearest_dist = dist_to_old.min(dim=1).values
    else:
        # If no old centers, treat nearest_dist as infinity => pick first centroid random
        nearest_dist = torch.full((new_data.size(0),), float("inf"), device=device)

    # Step B: Iteratively pick `needed` new centroids
    # -----------------------------------------------
    for i in range(needed):
        # Probability of picking each point is proportional to nearest_dist^2
        dist_sq = nearest_dist  # shape [N]
        total = dist_sq.sum()

        if total <= 1e-12:
            # If sum of distances is extremely small, pick random to avoid numerical issues
            idx = torch.randint(0, new_data.size(0), (1,), device=device).item()
        else:
            # Sample a random threshold
            r = torch.rand(1, device=device).item() * total.item()

            # Walk through the cumulative sum to find which point crosses r
            cumulative = 0.0
            idx = 0
            for j in range(new_data.size(0)):
                cumulative += dist_sq[j].item()
                if cumulative >= r:
                    idx = j
                    break

        # Add the chosen center
        center_chosen = new_data[idx : idx + 1]  # shape [1, d]
        chosen.append(center_chosen)

        # Update nearest_dist to reflect new center
        diff_new = new_data - center_chosen  # shape [N, d]
        dist_new = (diff_new**2).sum(dim=1)  # shape [N]
        nearest_dist = torch.minimum(nearest_dist, dist_new)

    # Stack chosen new centroids
    new_centers = torch.cat(chosen, dim=0)
    return new_centers


# def perform_balance_evolve_clusteringjk(
#     x_c_current,  # numpy array of shape (#points, d)
#     y_syn,  # Not used in this snippet, but left for future expansions
#     c,  # class label (unused in snippet, but you can log it if needed)
#     n_c,  # desired number of clusters
#     x_syn_c,  # previous centroids (Tensor or None)
#     args,
#     data,
# ):
#     """
#     Incremental K-means with possible mismatch between old centroids and new desired cluster count.
#     - x_c_current: cumulative data for class c (numpy array)
#     - n_c: number of clusters for class c
#     - x_syn_c: previous centroids (None if first increment).
#       If x_syn_c is provided but has fewer/more rows than n_c, we handle it by adding or removing centroids.
#     - returns updated x_syn_c (shape: [n_c, d])
#     """
#     device = torch.device(args.device)
#     x_c_torch = torch.tensor(x_c_current, dtype=torch.float32, device=device)
#
#     # For reproducibility
#     with torch.random.fork_rng():
#         torch.manual_seed(args.seed)
#
#         # --- Step 1: Initialize or adapt old centroids ---
#         if x_syn_c is None:
#             # No old centroids: pick n_c random distinct points
#             if x_c_torch.size(0) < n_c:
#                 raise ValueError(
#                     f"Not enough data to pick {n_c} distinct centroids for class {c}."
#                 )
#             rand_indices = torch.randperm(x_c_torch.size(0))[:n_c]
#             centers = x_c_torch[rand_indices].clone()
#
#         else:
#             # Existing centroids
#             old_count = x_syn_c.shape[0]
#             if old_count == n_c:
#                 centers = x_syn_c.clone()
#             elif old_count < n_c:
#                 # Need more centroids: keep old, add random
#                 centers = x_syn_c.clone()
#                 needed = n_c - old_count
#                 if x_c_torch.size(0) < needed:
#                     raise ValueError(
#                         f"Not enough data to pick {needed} new centroids; have only {x_c_torch.size(0)} points."
#                     )
#                 rand_indices = torch.randperm(x_c_torch.size(0))[:needed]
#                 new_centers = x_c_torch[rand_indices].clone()
#                 centers = torch.cat([centers, new_centers], dim=0)
#             else:
#                 # Too many old centroids: reduce them
#                 centers = x_syn_c[:n_c].clone()
#
#         # --- Step 2: Standard K-means ---
#         num_iters = 100
#         for _ in range(num_iters):
#             # Compute distance from each point to each center
#             diff = x_c_torch.unsqueeze(1) - centers.unsqueeze(0)  # [points, n_c, d]
#             dist = (diff**2).sum(dim=2)  # [points, n_c]
#
#             assignments = dist.argmin(dim=1)  # [points]
#
#             # Update each cluster center
#             for j in range(n_c):
#                 mask = assignments == j
#                 if mask.sum() > 0:
#                     centers[j] = x_c_torch[mask].mean(dim=0)
#
#         return centers
