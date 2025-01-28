from tqdm import trange

from graphslim.condensation.gcond_base import GCondBase
from graphslim.dataset.utils import save_reduced, load_reduced, get_previous_split
from graphslim.evaluation.utils import verbose_time_memory
from graphslim.models import *
from graphslim.utils import *


class GCondX(GCondBase):
    """
    A structure-free variant of GCond. "Graph Condensation for Graph Neural Networks" https://cse.msu.edu/~jinwei2/files/GCond.pdf
    """

    def __init__(self, setting, data, args, **kwargs):
        super(GCondX, self).__init__(setting, data, args, **kwargs)

    @verbose_time_memory
    def reduce(self, data, verbose=True):
        args = self.args
        feat_syn, labels_syn = to_tensor(
            self.feat_syn, label=data.labels_syn, device=self.device
        )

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
        feat_init = self.init(with_adj=False)
        if args.evolve:
            feat_init = feat_init.to(self.device)
            current_si = args.si
            prev_si = get_previous_split(args.si)
            if prev_si is not None:
                args.si = prev_si
                _, pre_feat, pre_labels = load_reduced(args)
                print("Using previous centroids from:", prev_si)
                args.si = current_si

                if labels_syn is not None:
                    # Number of classes - adjust if you store nclass differently
                    num_classes = int(pre_labels.max().item() + 1)

                    for c in range(num_classes):
                        # Indices in new data for label c
                        new_mask = (labels_syn == c).nonzero(as_tuple=False).flatten()
                        # Indices in old data for label c
                        old_mask = (pre_labels == c).nonzero(as_tuple=False).flatten()

                        # If either is empty, skip
                        if new_mask.numel() == 0 or old_mask.numel() == 0:
                            continue

                        k = min(new_mask.numel(), old_mask.numel())

                        new_indices = new_mask[:k]
                        old_indices = old_mask[:k]

                        # Replace in feat_init
                        feat_init[new_indices] = pre_feat[old_indices]

        self.feat_syn.data.copy_(feat_init)

        self.adj_syn = torch.eye(feat_init.shape[0], device=self.device)

        adj = normalize_adj_tensor(adj, sparse=True)

        outer_loop, inner_loop = self.get_loops(args)
        loss_avg = 0
        best_val = 0
        count = 0

        model = eval(args.condense_model)(
            feat_syn.shape[1], args.hidden, data.nclass, args
        ).to(self.device)
        for it in trange(args.epochs):
            # seed_everything(args.seed + it)

            model.initialize()
            model_parameters = list(model.parameters())
            optimizer_model = torch.optim.Adam(model_parameters, lr=args.lr)
            model.train()

            for ol in range(outer_loop):
                model = self.check_bn(model)
                loss = self.train_class(model, adj, features, labels, labels_syn, args)
                loss_avg += loss.item()

                self.optimizer_feat.zero_grad()
                self.optimizer_pge.zero_grad()
                loss.backward()

                if ol % 5 < 1:
                    self.optimizer_pge.step()
                else:
                    self.optimizer_feat.step()

                feat_syn_inner = feat_syn.detach()
                adj_syn_inner_norm = self.adj_syn
                feat_syn_inner_norm = feat_syn_inner
                for j in range(inner_loop):
                    optimizer_model.zero_grad()
                    output_syn_inner = model.forward(
                        feat_syn_inner_norm, adj_syn_inner_norm
                    )
                    loss_syn_inner = F.nll_loss(output_syn_inner, labels_syn)
                    loss_syn_inner.backward()
                    optimizer_model.step()  # update gnn param

            loss_avg /= data.nclass * outer_loop
            if it in args.checkpoints:
                data.adj_syn, data.feat_syn, data.labels_syn = (
                    torch.eye(self.feat_syn.shape[0]).detach(),
                    self.feat_syn.detach(),
                    labels_syn.detach(),
                )
                best_val, count = self.intermediate_evaluation(
                    best_val, loss_avg, count=count
                )
            if count >= 3:
                break

        return data
