from tqdm import trange
from sklearn.neighbors import KNeighborsClassifier
import numpy as np
from sklearn.neighbors import kneighbors_graph
import scipy.sparse as sp
from graphslim.condensation.gcond_base import GCondBase
from graphslim.dataset.utils import save_reduced
from graphslim.evaluation.utils import verbose_time_memory
from graphslim.models import *
from graphslim.utils import *
import torch.nn.functional as F


class DosCondX(GCondBase):
    """
    A structure-free variant of DosCond. "Condensing Graphs via One-Step Gradient Matching" https://arxiv.org/abs/2206.07746
    """

    def __init__(self, setting, data, args, **kwargs):
        super(DosCondX, self).__init__(setting, data, args, **kwargs)

    @verbose_time_memory
    def reduce(self, data, verbose=True):
        args = self.args
        feat_syn, labels_syn = to_tensor(
            self.feat_syn, label=data.labels_syn, device=self.device
        )
        if args.soft_label:
            # to logits
            labels_syn = torch.exp(F.one_hot(labels_syn, data.nclass).float())
            labels_syn = torch.nn.Parameter(labels_syn)
            # Add labels_syn to the optimizer
            # self.optimizer_labels = torch.optim.SGD([labels_syn], lr=args.lr_y, momentum=0.9)
            self.optimizer_labels = torch.optim.Adam([labels_syn], lr=args.lr_y)
        if args.setting == "trans":
            features, adj, labels = to_tensor(
                data.feat_full,
                data.adj_full,
                label=data.labels_full,
                device=self.device,
            )
        else:
            features, adj, labels = to_tensor(
                data.feat_train,
                data.adj_train,
                label=data.labels_train,
                device=self.device,
            )

        # initialization the features
        feat_init = self.init(with_adj=False, agg=True, reuse_init=False)
        # feat_0, feat_1, feat_2= self.init(with_adj=False, agg=True)
        # feats = torch.stack([feat_0, feat_1, feat_2], dim=0)  # Shape: (3, n, d)

        # alpha = torch.nn.Parameter(torch.zeros(3))
        # self.optimizer_alpha = torch.optim.Adam([alpha], lr=1e-4)
        # alpha_weights = torch.softmax(alpha, dim=0)  # Shape: (3,)
        # alpha_weights = alpha_weights.view(3, 1, 1)  # Shape: (3, 1, 1)

        # self.feat_syn = torch.sum(feats * alpha_weights, dim=0)  # Shape: (n, d)
        adj = normalize_adj_tensor(adj, sparse=True)
        self.feat_syn.data.copy_(feat_init)
        self.adj_syn = torch.eye(feat_init.shape[0], device=self.device)
        data.feat_syn, data.adj_syn = self.feat_syn, self.adj_syn
        best_val = self.intermediate_evaluation(best_val=0, loss_avg=0)

        loss_avg = 0
        best_val = 0
        # data.adj_syn, data.feat_syn, data.labels_syn = torch.eye(
        #    self.feat_syn.shape[0]).detach(), self.feat_syn.detach(), labels_syn.detach()
        # best_val = self.intermediate_evaluation(best_val, loss_avg)

        outer_loop, inner_loop = self.get_loops(args)

        model = eval(args.condense_model)(
            feat_syn.shape[1], args.hidden, data.nclass, args
        ).to(self.device)

        # pretrain epoch

        bar = trange(args.epochs)

        for it in bar:
            # seed_everything(args.seed + it)

            model.initialize()
            model_parameters = list(model.parameters())
            self.optimizer_model = torch.optim.Adam(model_parameters, lr=args.lr)
            # pre_val = model.fit_with_val(data, 1, setting=args.setting, reduced=False)
            with torch.no_grad():
                emb_real, _ = model.forward(features, adj, output_layer_features=True)
                model.train()

            loss_avg = 0
            for ol in range(outer_loop):
                # model = self.check_bn(model)
                if args.gm:
                    loss_gm = self.train_class(
                        model,
                        adj,
                        features,
                        labels,
                        labels_syn,
                        args,
                        soft=args.softclass,
                    )
                else:
                    loss_gm = 0
                    if args.dm:
                        flag = None
                        loss_dm, flag = self.train_dm_class(
                            model, emb_real, self.feat_syn, self.adj_syn, args, flag
                        )
                    else:
                        loss_dm = 0

                if args.label_kld:
                    output_syn = model.forward(self.feat_syn, self.adj_syn)
                    loss_label = torch.nn.KLDivLoss(
                        reduction="batchmean", log_target=True
                    )(output_syn / args.tmp, labels_syn / args.tmp)
                else:
                    loss_label = 0
                    # loss_feat = torch.nn.KLDivLoss(reduction="batchmean",log_target=True)(features, self.feat_syn)

                # Combine losses
                loss = loss_gm + loss_dm + loss_label

                loss_avg += loss.item()

                self.optimizer_feat.zero_grad()
                if args.soft_label:
                    self.optimizer_labels.zero_grad()
                    loss.backward()
                    if args.soft_label:
                        self.optimizer_labels.step()
                        self.optimizer_feat.step()

                # Normalize labels to maintain valid probabilities

                feat_syn_inner = feat_syn.detach()
                adj_syn_inner_norm = self.adj_syn
                feat_syn_inner_norm = feat_syn_inner
                for j in range(inner_loop):
                    self.optimizer_model.zero_grad()
                    output_syn_inner = model.forward(
                        feat_syn_inner_norm, adj_syn_inner_norm
                    )
                    if args.soft_label:
                        loss_inner = torch.nn.KLDivLoss(
                            reduction="batchmean", log_target=True
                        )(output_syn_inner, labels_syn)
                    else:
                        loss_inner = F.nll_loss(output_syn_inner, labels_syn)

                    loss_inner.backward()
                    self.optimizer_model.step()  # update gnn param

            loss_avg /= outer_loop
            bar.set_postfix(loss=loss_avg)
            if it in args.checkpoints:
                data.adj_syn, data.feat_syn, data.labels_syn = (
                    torch.eye(self.feat_syn.shape[0]).detach(),
                    self.feat_syn.detach(),
                    labels_syn.detach(),
                )
                best_val = self.intermediate_evaluation(best_val, loss_avg)

        return data

    def conv_emb(self, model, features, adj, labels, setting="trans", mask=None):
        # If labels are one-hot encoded, convert them to class indices
        if labels.dim() > 1:
            labels = torch.argmax(labels, dim=-1)
        else:
            labels = labels.long()
            # Get embeddings from the model
            embedding_real_output = model.forward(
                features, adj, output_layer_features=True
            )
            # Ensure embedding_real is correctly extracted
            if isinstance(embedding_real_output, tuple):
                embedding_real, _ = embedding_real_output
            else:
                embedding_real = embedding_real_output

        # Apply mask if setting is 'trans' and mask is provided
        if setting == "trans":
            if mask is not None:
                embedding_real = embedding_real[mask]
                y = labels[mask]
            else:
                raise ValueError(
                    "Mask is None but setting is 'trans'. Provide a valid mask."
                )
        else:
            y = labels

        # Compute mean embeddings for each class
        unique_classes = torch.unique(y)
        mean_emb_list = []
        for cls in unique_classes:
            cls_embeddings = embedding_real[y == cls]
            if cls_embeddings.size(0) > 0:
                mean_emb = torch.mean(cls_embeddings, dim=0)
                mean_emb_list.append(mean_emb)
            else:
                # Handle the case where there are no embeddings for this class
                # You can skip or add a zero vector
                mean_emb_list.append(torch.zeros_like(embedding_real[0]))
                mean_emb = torch.stack(mean_emb_list)
                return mean_emb

    def train_dm_class(
        self, model, emb_real, feat_syn, adj_syn, args=None, selected_flag=None
    ):
        # Initialize the selected_flag if it's the first time calling this function
        if selected_flag is None:
            selected_flag = torch.zeros(
                self.data.labels_train.shape[0], dtype=torch.bool
            )

        emb_syn, _ = model.forward(feat_syn, adj_syn, output_layer_features=True)
        loss_emb = 0

        for i in range(len(emb_syn)):
            if i == args.nlayers - 1:
                break
            for c in range(self.data.nclass):
                coeff = self.num_class_dict[c] / self.nnodes_syn

                st_id, ed_id = self.syn_class_indices[c]
                num_syn_samples = emb_syn[i][st_id:ed_id].shape[0]

                # Create a mask for samples belonging to the current class and not yet selected
                class_mask = (self.data.labels_train == c) & (~selected_flag)
                available_indices = class_mask.nonzero(as_tuple=False).squeeze()

                # Ensure available_indices is 1D (in case of single-element tensors)
                if available_indices.dim() == 0:
                    available_indices = available_indices.unsqueeze(0)

                # Check the number of available samples
                num_available_samples = available_indices.shape[0]

                if num_available_samples == 0:
                    print(f"No available samples left for class {c}. Skipping.")
                    continue  # Skip this class if no samples are available

                # Non-repeating sampling
                if num_available_samples >= num_syn_samples:
                    selected_indices = available_indices[
                        torch.randperm(num_available_samples)[:num_syn_samples]
                    ]
                else:
                    # If fewer samples available, take all of them
                    selected_indices = available_indices[
                        torch.randperm(num_available_samples)
                    ]

                # Update selected_flag to mark these indices as used
                selected_flag[selected_indices] = True

                if args.setting == "trans":
                    emb_real_selected = emb_real[i][self.data.train_mask][
                        selected_indices
                    ]
                    emb_real_class = emb_real[i][self.data.train_mask][class_mask]
                else:
                    emb_real_selected = emb_real[i][selected_indices]
                    emb_real_class = emb_real[i][class_mask]

                emb_syn_selected = emb_syn[i][st_id:ed_id]

                # Compute the loss between real and synthetic embeddings
                loss_emb += coeff * dist(
                    emb_real_selected, emb_syn_selected, method="l1"
                )

        return loss_emb, selected_flag

    def intermediate_evaluation(
        self, best_val, loss_avg=None, save=True, save_valid_acc=False
    ):
        """
        Performs intermediate evaluation and saves the best model.

        Parameters
        ----------
        best_val : float
            The best validation accuracy observed so far.
        loss_avg : float
            The average loss.
        save : bool, optional
            Whether to save the model (default is True).

        Returns
        -------
        float
            The updated best validation accuracy.
        """
        data = self.data
        args = self.args
        if args.verbose:
            print("loss_avg: {}".format(loss_avg))

        res = []

        for i in range(args.run_inter_eval):
            res.append(
                self.test_with_val(
                    verbose=False, setting=args.setting, iters=args.eval_epochs
                )
            )

        res = np.array(res).T
        current_val = res[0].mean()
        args.logger.info(
            "\nVal:  {:.4f} +/- {:.4f}".format(100 * current_val, 100 * res[0].std())
        )
        args.logger.info(
            "Test: {:.4f} +/- {:.4f}".format(100 * res[1].mean(), 100 * res[1].std())
        )

        if save and current_val > best_val:
            best_val = current_val
            save_reduced(data.adj_syn, data.feat_syn, data.labels_syn, args)
        return best_val

    def prototype_based_classification(
        self, data, final_feat_agg_val, final_feat_agg_test
    ):
        """
        Perform classification using K-Nearest Neighbors (KNN) based on labeled data.

        Parameters
        ----------
        final_feat_agg_val : tensor
        Aggregated feature matrix for the validation set.
        final_feat_agg_test : tensor
        Aggregated feature matrix for the test set.
        data : object
        Data object containing features and labels.
        - data.feat_syn: Labeled synthetic features for training the KNN classifier.
        - data.labels_syn: Corresponding labels for the synthetic features.

        Returns
        -------
        tuple
        Validation accuracy and test accuracy.
        """

        # Get the labeled synthetic data (used as training data for KNN)
        feat_syn = data.feat_syn
        labels_syn = data.labels_syn

        # Convert synthetic features and labels to numpy arrays (needed for scikit-learn)
        feat_syn = (
            feat_syn.detach().cpu().numpy()
            if isinstance(feat_syn, torch.Tensor)
            else feat_syn
        )
        labels_syn = (
            labels_syn.detach().cpu().numpy()
            if isinstance(labels_syn, torch.Tensor)
            else labels_syn
        )

        # Define the KNN classifier (you can adjust n_neighbors as needed)
        knn = KNeighborsClassifier(n_neighbors=5)  # Use 5 neighbors by default

        # Fit the KNN classifier on the synthetic labeled data
        knn.fit(feat_syn, labels_syn)

        # Classify the aggregated features of the validation and test sets
        val_preds = knn.predict(
            final_feat_agg_val.detach().cpu().numpy()
            if isinstance(final_feat_agg_val, torch.Tensor)
            else final_feat_agg_val
        )
        test_preds = knn.predict(
            final_feat_agg_test.detach().cpu().numpy()
            if isinstance(final_feat_agg_test, torch.Tensor)
            else final_feat_agg_test
        )

        # Calculate the accuracy
        val_acc = np.mean(
            val_preds == data.labels_val.cpu().numpy()
        )  # Validation accuracy
        test_acc = np.mean(
            test_preds == data.labels_test.cpu().numpy()
        )  # Test accuracy

        return val_acc, test_acc

    def simple_classification(self, data, final_feat_agg_val, final_feat_agg_test):
        """
        Perform classification using all synthetic data as prototypes and matrix multiplication for similarity-based assignment.

        Parameters
        ----------
        final_feat_agg_val : tensor
        Aggregated feature matrix for the validation set.
        final_feat_agg_test : tensor
        Aggregated feature matrix for the test set.
        data : object
        Data object containing features and labels.
        - data.feat_syn: Labeled synthetic features for training the classifier.
        - data.labels_syn: Corresponding labels for the synthetic features.

        Returns
        -------
        tuple
        Validation accuracy and test accuracy.
        """

        # Step 1: Get the synthetic data (used as training data for classifier)
        feat_syn = data.feat_syn
        labels_syn = data.labels_syn

        # Convert synthetic features and labels to numpy arrays if they are torch tensors
        feat_syn = (
            feat_syn.detach().cpu().numpy()
            if isinstance(feat_syn, torch.Tensor)
            else feat_syn
        )
        labels_syn = (
            labels_syn.detach().cpu().numpy()
            if isinstance(labels_syn, torch.Tensor)
            else labels_syn
        )

        # Step 2: One-hot encode the synthetic labels
        n_classes = np.max(labels_syn) + 1  # Assuming labels are 0-indexed
        labels_syn_onehot = np.eye(n_classes)[labels_syn]  # Convert to one-hot encoding

        # Step 3: Compute the similarity (dot product) between the validation/test nodes and all synthetic samples
        def compute_similarities(embeddings, prototypes):
            """
            Compute the similarity between each embedding and all prototypes using matrix multiplication.
            """
            # Matrix multiplication: embeddings @ prototypes.T
            similarities = embeddings @ prototypes.T  # Shape: (n_samples, n_prototypes)
            return similarities

        # Step 4: Compute the similarities for the validation and test sets
        val_similarities = compute_similarities(
            final_feat_agg_val, feat_syn
        )  # Shape: (val_samples, syn_samples)
        test_similarities = compute_similarities(
            final_feat_agg_test, feat_syn
        )  # Shape: (test_samples, syn_samples)

        # Step 5: Assign labels based on similarity to all synthetic samples
        # We use argmax to pick the class with the highest similarity
        def assign_labels_by_similarity(similarities, labels):
            """
            Assign labels based on similarity, using the synthetic labels of the most similar samples.
            """
            # For each sample, calculate the weighted labels based on similarity
            # Normalize similarity to get weights
            weights = similarities / similarities.sum(
                axis=1, keepdims=True
            )  # Normalize similarity to get weights
            weighted_labels = np.dot(
                weights, labels
            )  # Compute weighted sum of one-hot labels

            # Choose the class with the highest similarity (argmax of weighted labels)
            return np.argmax(weighted_labels, axis=1)

        # Step 6: Assign labels for the validation and test sets
        val_label_predictions = assign_labels_by_similarity(
            val_similarities, labels_syn_onehot
        )
        test_label_predictions = assign_labels_by_similarity(
            test_similarities, labels_syn_onehot
        )

        # Step 7: Calculate accuracy
        val_labels = data.labels_val
        test_labels = data.labels_test

        val_acc = np.mean(
            val_label_predictions == val_labels.cpu().numpy()
        )  # Validation accuracy
        test_acc = np.mean(
            test_label_predictions == test_labels.cpu().numpy()
        )  # Test accuracy

        return val_acc, test_acc


def dist(x, y, method="l1"):
    if method == "mse":
        dist_ = (x - y).pow(2).sum()
    elif method == "l1":
        dist_ = (x - y).abs().sum()
    elif method == "l1_mean":
        n_b = x.shape[0]
        dist_ = (x - y).abs().reshape(n_b, -1).mean(-1).sum()
    elif method == "cos":
        x = x.reshape(x.shape[0], -1)
        y = y.reshape(y.shape[0], -1)
        dist_ = torch.sum(
            1
            - torch.sum(x * y, dim=-1)
            / (torch.norm(x, dim=-1) * torch.norm(y, dim=-1) + 1e-6)
        )
        return dist_
