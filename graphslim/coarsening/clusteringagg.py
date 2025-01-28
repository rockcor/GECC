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


class ClusterAgg(Coarsen):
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
        start_total = timer()

        if args.setting == "trans":
            # if args.dataset in ['ogbn-products','ogbn-arxiv']:
            if args.dataset in ["ogbn-products"]:
                device = torch.device(args.device)

                # Move full feature matrix to the GPU if memory allows
                # data.feat_full = torch.from_numpy(data.x).to(device)
                data.feat_full = data.feat_full.to(device)

                # Pre-allocate a tensor for the final node embeddings (aggregated features for each node)
                num_nodes, feature_dim = data.feat_full.size()
                final_feat_agg = torch.zeros((num_nodes, feature_dim), device=device)

                # Set up NeighborSampler for mini-batch processing and sampling neighbors
                # train_loader = GraphSAINTSampler(
                #     data,               # Full edge index of the graph
                #     batch_size=1024,               # Adjust batch size according to available memory
                #     num_workers=4
                # )
                # train_loader = GraphSAINTSampler(
                # data,                      # The full data object containing the graph
                # batch_size=1024,           # Adjust batch size according to available memory
                # walk_length=2,             # Length of each random walk
                # num_steps=5,               # Number of iterations per epoch
                # sample_coverage=0,         # Coverage of nodes (0 means no restriction)
                # save_dir=None,             # Optional directory to save the sampled subgraphs
                # num_workers=4              # Adjust based on CPU cores
                # )
                train_loader = NeighborSampler(
                    edge_index=data.edge_index,  # Full edge index of the graph
                    sizes=[15, 10],  # Number of neighbors to sample at each hop
                    batch_size=1024,  # Adjust batch size according to available memory
                    shuffle=True,
                    num_workers=4,  # Adjust based on CPU cores
                )

                alpha = args.agg_alpha
                beta = args.agg_beta
                gamma = args.agg_gamma

                # Process each batch with neighbor sampling
                for batch_size, n_id, adjs in train_loader:
                    adjs = [adj.to(device) for adj in adjs]
                    first_hop_adj, second_hop_adj = adjs[0], adjs[1]

                    data.feat_agg_hop0 = data.feat_full[n_id].to(
                        device
                    )  # Node features for sampled nodes
                    row, col = first_hop_adj.edge_index
                    data.feat_agg_hop1 = scatter_add(
                        data.feat_agg_hop0[row],
                        col,
                        dim=0,
                        dim_size=data.feat_agg_hop0.size(0),
                    )
                    row, col = second_hop_adj.edge_index
                    data.feat_agg_hop2 = scatter_add(
                        data.feat_agg_hop1[row],
                        col,
                        dim=0,
                        dim_size=data.feat_agg_hop0.size(0),
                    )
                    feat_agg = (
                        alpha * data.feat_agg_hop1
                        + beta * data.feat_agg_hop2
                        + gamma * data.feat_agg_hop0
                    )
                    final_feat_agg[n_id] = feat_agg
            else:
                data.adj_fully = to_tensor(data.adj_full, device=args.device)
                data.first_hop = normalize_adj_tensor(data.adj_fully, sparse=True)
                data.second_hop = matmul(data.first_hop, data.first_hop)
                alpha = args.agg_alpha
                beta = args.agg_beta
                gamma = args.agg_gamma
                data.feat_agg_hop0 = to_tensor(data.feat_full, device=args.device)
                data.feat_agg_hop1 = matmul(data.first_hop, data.feat_agg_hop0).float()
                data.feat_agg_hop2 = matmul(data.second_hop, data.feat_agg_hop0).float()
                # feat_agg = data.feat_full
                final_feat_agg = (
                    alpha * data.feat_agg_hop1
                    + beta * data.feat_agg_hop2
                    + gamma * data.feat_agg_hop0
                )

        else:
            data.adj_fully = to_tensor(data.adj_train)
            data.first_hop = normalize_adj_tensor(data.adj_fully, sparse=True)
            data.second_hop = matmul(data.first_hop, data.first_hop)

            alpha = args.agg_alpha
            beta = args.agg_beta
            gamma = args.agg_gamma
            data.feat_agg_hop0 = data.feat_train
            data.feat_agg_hop1 = matmul(data.first_hop, data.feat_agg_hop0).float()
            data.feat_agg_hop2 = matmul(data.second_hop, data.feat_agg_hop0).float()
            final_feat_agg = (
                alpha * data.feat_agg_hop1
                + beta * data.feat_agg_hop2
                + gamma * data.feat_agg_hop0
            )
        end_agg = timer()  # End timer for the entire clustering process
        args.logger.info(
            f"================Finished Aggregation in {end_agg - start_total:.2f} seconds================="
        )

        if hasattr(data, "labels_syn") and data.labels_syn is not None:
            y_syn = data.labels_syn
            self.labels_train = data.labels_train
            y_train = data.labels_train
            data.n_classes = len(np.unique(y_syn))  # only count class in trainset
            print(f"#class in training set {data.n_classes}")
        else:
            print("start preparing select")
            y_syn, y_train = self.prepare_select(data, args)

        x_train = (
            final_feat_agg[data.train_mask]
            if args.setting == "trans"
            else final_feat_agg
        )
        x_syn = torch.zeros(y_syn.shape[0], x_train.shape[1])

        args.logger.info(
            f"================Starting {args.clustering_method}================="
        )

        for c in trange(data.nclass):
            x_c = x_train[y_train == c].cpu().numpy()
            n_c = (y_syn == c).sum().item()
            x_syn = perform_iterative_clustering(x_c, y_syn, c, n_c, x_syn, args, data)
            # if x_c.shape[0] > 10000:
            #     args.logger.info(f"batch clustering for class {c}")
            #     x_syn = perform_large_clustering(x_c, y_syn, c, n_c, x_syn, args)
            # else:
            #     if args.clustering_method == "kmeans":
            #         k_means = BisectingKMeans(n_clusters=n_c, random_state=args.seed)
            #         k_means.fit(x_c)
            #         clusters = torch.from_numpy(k_means.predict(x_c)).long()
            #         x_syn[y_syn == c] = scatter_mean(torch.tensor(x_c), clusters, dim=0)
            #     elif args.clustering_method == "cmeans":
            #         cntr, _, _, _, _, _, _ = fuzz.cluster.cmeans(
            #             x_c.T, n_c, args.fuzziness, error=1e-6, maxiter=300, init=None
            #         )
            #         x_syn[y_syn == c] = torch.tensor(cntr).float()
        end_total = timer()  # End timer for the entire clustering process
        args.logger.info(
            f"================Finished {args.clustering_method} in {end_total - start_total:.2f} seconds================="
        )

        data.feat_syn, data.labels_syn = x_syn.to(x_train.device), y_syn
        data.adj_syn = torch.eye(data.feat_syn.shape[0])

        if save:
            save_reduced(data.adj_syn, data.feat_syn, data.labels_syn, args)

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


def perform_large_clustering(x_c, y_syn, c, n_c, x_syn, args):
    target_shape = x_syn[y_syn == c].shape[0]

    if n_c <= 0:
        # Skip clustering if there are no samples for this class
        print(f"Skipping class {c} as no samples found.")
        return x_syn  # No changes made to x_syn for this class
    if args.clustering_method == "kmeans":
        if n_c > 0:  # Proceed only if we have a valid number of clusters
            k_means = MiniBatchKMeans(
                n_clusters=n_c, random_state=args.seed, batch_size=1024
            )
            k_means.fit(x_c)

            # Convert clusters to torch tensor
            clusters = torch.from_numpy(k_means.predict(x_c)).long()
            x_c = torch.from_numpy(x_c)
            clustered_data = scatter_mean(x_c, clusters, dim=0)

            # Adjust result shape to match target_shape
            clustered_data = adjust_tensor_shape(clustered_data, target_shape)

            x_syn[y_syn == c] = clustered_data

    elif args.clustering_method == "cmeans":
        if n_c > 0:  # Proceed only if we have a valid number of clusters
            # FCM clustering on the entire dataset
            # sample_size = min(10000, x_c.shape[0])  # Use 10,000 samples or fewer if data is smaller
            # sample_indices = np.random.choice(range(x_c.shape[0]), sample_size, replace=False)
            # cntr, _, _, _, _, _, _ = fuzz.cluster.cmeans(x_c.T, n_c, args.fuzziness, error=1e-6, maxiter=300, init=None)
            cntr = mini_batch_cmeans(x_c.T, n_c, args.fuzziness, batch_size=1024)

            # Convert FCM centers to tensor and adjust shape
            cntr_tensor = torch.tensor(cntr).float()
            cntr_tensor = adjust_tensor_shape(cntr_tensor, target_shape)

            x_syn[y_syn == c] = cntr_tensor

    else:
        raise ValueError("Unknown clustering method")
    return x_syn


def mini_batch_cmeans(data, n_clusters, fuzziness=2, batch_size=100, maxiter=300):
    n_features, n_samples = data.shape

    # Initialize cluster centers
    centers = data[
        :, np.random.choice(n_samples, n_clusters, replace=False)
    ]  # Shape: (n_features, n_clusters)

    for iteration in range(maxiter):
        # Sample a batch of data
        batch_indices = np.random.choice(n_samples, batch_size, replace=False)
        batch_data = data[:, batch_indices]  # Shape: (n_features, batch_size)

        # Compute distances from batch data to cluster centers
        diff = (
            centers[:, :, np.newaxis] - batch_data[:, np.newaxis, :]
        )  # Shape: (n_features, n_clusters, batch_size)
        distances = np.linalg.norm(diff, axis=0)  # Shape: (n_clusters, batch_size)

        # Avoid division by zero
        distances = np.fmax(distances, np.finfo(np.float64).eps)

        # Compute initial membership matrix u0
        exponent = -2 / (fuzziness - 1)
        u0 = distances**exponent
        u0 /= np.sum(u0, axis=0, keepdims=True)  # Shape: (n_clusters, batch_size)

        # FCM clustering on the batch data using u0 as init
        cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
            batch_data, n_clusters, fuzziness, error=1e-6, maxiter=1, init=u0
        )

        # Update cluster centers
        # Option 1: Directly replace centers with cntr
        # centers = cntr  # cntr shape: (n_features, n_clusters)

        # Option 2: Incremental update (more suitable for mini-batch)
        # Compute the weighted average of old centers and new centers
        centers = (centers * iteration + cntr.T) / (iteration + 1)

    # Transpose centers back to (n_clusters, n_features)
    centers = centers.T  # Shape: (n_clusters, n_features)

    return centers


def adjust_tensor_shape(tensor, target_shape):
    """Adjusts the shape of the tensor to match target_shape by padding or truncating."""
    if tensor.shape[0] < target_shape:
        padding = target_shape - tensor.shape[0]
        tensor = torch.cat([tensor, tensor[:padding]])
    elif tensor.shape[0] > target_shape:
        tensor = tensor[:target_shape]
    return tensor


def perform_iterative_clustering(x_c, y_syn, c, n_c, x_syn, args, data):
    """
    Perform iterative clustering for class c, balancing between:
    1) Minimizing k-means distance between real samples and cluster centers.
    2) Minimizing distance between final aggregated features and reconstructed_x_syn.
    3) Minimizing distance between feat_hop2 and reconstructed_x_syn.

    Parameters
    ----------
    x_c : torch.Tensor
        Samples of class c from the training set. Shape: (#samples_class_c, d)
    y_syn : torch.Tensor
        Synthetic labels. Shape: (#synthetic_samples,)
    c : int
        Current class label.
    n_c : int
        Number of synthetic samples needed for class c.
    x_syn : torch.Tensor
        Synthetic features for all synthetic samples. Will be updated for class c.
    args : namespace
        Arguments including data, logger, device, clustering_epochs, etc.

    Returns
    -------
    x_syn : torch.Tensor
        Updated synthetic features for the samples of class c.
    """
    device = args.device
    y_syn = torch.from_numpy(y_syn)
    if not isinstance(x_c, torch.Tensor):
        x_c = torch.tensor(x_c, dtype=torch.float32, device=device)

    d = x_c.shape[1]  # feature dimension
    c_idx = torch.where(y_syn == c)[0]

    # Initialize synthetic features for class c
    x_syn_c = torch.zeros(n_c, d, device=device)

    # Initialize cluster centers by random sample from x_c
    rand_indices = torch.randperm(x_c.size(0))[:n_c]
    centers = x_c[rand_indices].clone()

    # Compute hop features
    feat_agg_hop0 = data.feat_train.to(device)
    feat_agg_hop1 = data.feat_agg_hop1.to(device)
    feat_agg_hop2 = data.feat_agg_hop2.to(device)

    # Subset for the synthetic indices related to class c
    # We'll aim to reconstruct these synthetic points from P and x_c
    target_feat_hop2 = feat_agg_hop2[c_idx]  # (n_c, d)

    # Initialize alpha, beta, gamma
    # Start with alpha=0, beta=1, gamma=0 as per instructions
    param_alpha = torch.nn.Parameter(torch.zeros(1, device=device))
    param_gamma = torch.nn.Parameter(torch.zeros(1, device=device))
    # param_beta = torch.nn.Parameter(torch.zeros(1, device=device))
    param_beta = torch.nn.Parameter(torch.tensor([2.0], device=device))

    # Set weights for each part of the objective
    # Feel free to tune these hyperparameters
    final_agg_weight = 0.01
    hop2_weight = 1.0

    num_epochs = getattr(args, "clustering_epochs", 200)
    lr = 0.01
    optimizer = optim.Adam([param_alpha, param_beta, param_gamma], lr=lr)

    for epoch in range(num_epochs):
        alpha = torch.tanh(param_alpha)
        beta = torch.tanh(param_beta)
        gamma = torch.tanh(param_gamma)
        # Assignment step: assign each x_c to the nearest center
        diff = x_c.unsqueeze(1) - centers.unsqueeze(0)  # (#x_c, n_c, d)
        dist = (diff**2).sum(dim=2)  # (#x_c, n_c)
        assignments = dist.argmin(dim=1)  # (#x_c,)

        # Create assignment matrix P: (#x_c, n_c)
        P = torch.zeros(x_c.size(0), n_c, device=device)
        P[torch.arange(x_c.size(0)), assignments] = 1.0

        # K-means objective: sum of squared distances to assigned centers
        kmeans_obj = dist[torch.arange(x_c.size(0)), assignments].sum()

        # Update cluster centers
        for j in range(n_c):
            mask = assignments == j
            if mask.sum() > 0:
                centers[j] = x_c[mask].mean(dim=0)

        # Update synthetic features to match cluster centers
        x_syn_c = centers.clone()

        # reconstructed_x_syn: (n_c, d) from cluster assignments
        # If we consider each synthetic sample as a cluster center, we can reconstruct:
        # reconstructed_x_syn = P^T * x_c  => (n_c, d)
        reconstructed_x_syn = P.t().mm(x_c)  # (n_c, d)

        # Compute final_feat_agg
        final_feat_agg_c = (
            alpha * feat_agg_hop1[c_idx]
            + beta * feat_agg_hop2[c_idx]
            + gamma * feat_agg_hop0[c_idx]
        )

        # Objective:
        # We want to minimize:
        # kmeans_obj + final_agg_weight * ||final_feat_agg_c - reconstructed_x_syn||^2
        # + hop2_weight * ||feat_agg_hop2[c_idx] - reconstructed_x_syn||^2
        final_agg_loss = ((final_feat_agg_c - reconstructed_x_syn) ** 2).sum()
        hop2_loss = ((target_feat_hop2 - reconstructed_x_syn) ** 2).sum()

        total_loss = (
            kmeans_obj + final_agg_weight * final_agg_loss + hop2_weight * hop2_loss
        )

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        if hasattr(args, "logger"):
            args.logger.info(
                f"Epoch {epoch+1}/{num_epochs}, "
                f"Loss: {total_loss.item():.4f}, "
                f"Alpha: {alpha.item():.4f}, Beta: {beta.item():.4f}, Gamma: {gamma.item():.4f}"
            )
        else:
            print(
                f"Epoch {epoch+1}/{num_epochs}, "
                f"Loss: {total_loss.item():.4f}, "
                f"Alpha: {alpha.item():.4f}, Beta: {beta.item():.4f}, Gamma: {gamma.item():.4f}"
            )

    # Store the final synthetic features for class c
    x_syn[c_idx] = x_syn_c.cpu()

    return x_syn
