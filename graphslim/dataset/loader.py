import json
import os.path as osp
import os
import pickle

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from ogb.nodeproppred import PygNodePropPredDataset
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from torch_geometric.datasets import Planetoid, Coauthor, CitationFull, Amazon, Flickr, Reddit2
from torch_geometric.loader import NeighborSampler
from torch_geometric.utils import to_undirected, add_self_loops
from torch_sparse import SparseTensor
from dgl.data import FraudDataset
import shutil

from graphslim.dataset.convertor import ei2csr, csr2ei, from_dgl
from graphslim.dataset.utils import splits
from graphslim.utils import index_to_mask, to_tensor


def get_dataset(name='cora', args=None, load_path='../../data'):
    path = osp.join(load_path)
    # Create a dictionary that maps standard names to normalized names
    standard_names = ['flickr', 'reddit', 'dblp', 'cora_ml', 'physics', 'cs', 'cora', 'citeseer', 'pubmed', 'photo',
                      'computers', 'ogbn-products', 'ogbn-proteins', 'ogbn-papers100m', 'ogbn-arxiv', 'yelp', 'amazon']
    normalized_names = [name.lower().replace('-', '').replace('_', '') for name in standard_names]
    name_dict = dict(zip(normalized_names, standard_names))

    # Normalize the name input
    normalized_name = name.lower().replace('-', '').replace('_', '')

    if normalized_name in name_dict:
        name = name_dict[normalized_name]  # Transfer to standard name
        if name in ['flickr']:
            dataset = Flickr(root=path + '/flickr')
        elif name in ['reddit']:
            dataset = Reddit2(root=path + '/reddit')
        elif name in ['dblp', 'cora_ml', 'cora_full', 'citeseer_full']:
            dataset = CitationFull(root=path, name=name)
        elif name in ['physics', 'cs']:
            dataset = Coauthor(root=path, name=name)
        elif name in ['cora', 'citeseer', 'pubmed']:
            dataset = Planetoid(root=path, name=name)
        elif name in ['photo', 'computers']:
            dataset = Amazon(root=path, name=name)
        elif name in ['ogbn-arxiv']:
            dataset = DataGraphSAINT(root=path, dataset=name)
            dataset.num_classes = 40
        elif name in ['ogbn-products', 'ogbn-proteins', 'ogbn-papers100m']:
            dataset = PygNodePropPredDataset(name, root=path)
            ogb_splits = dataset.get_idx_split()
        elif name in ['yelp','amazon']:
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
    if name in ['ogbn-products', 'ogbn-proteins', 'ogbn-papers100m']:
        # Create train, validation, and test masks
        data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.train_mask[ogb_splits['train']] = True

        data.val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.val_mask[ogb_splits['valid']] = True

        data.test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.test_mask[ogb_splits['test']] = True
    # pyg2TransAndInd: add splits
    data = splits(data, args.split)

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


class TransAndInd:

    def __init__(self, data, dataset, norm=True):
        self.class_dict = None  # sample the training data per class when initializing synthetic graph
        self.samplers = None
        self.class_dict2 = None  # sample from the same class when training
        self.sparse_adj = None
        self.adj_full = None
        self.feat_full = None
        self.labels_full = None
        self.num_nodes = data.num_nodes
        self.train_mask, self.val_mask, self.test_mask = data.train_mask, data.val_mask, data.test_mask
        self.pyg_saint(data)
        if dataset in ['flickr', 'reddit', 'ogbn-arxiv']:
            self.edge_index = to_undirected(self.edge_index, self.num_nodes)
            if dataset in ['reddit', 'ogbn-arxiv']:
                feat_train = self.x[data.idx_train]
                scaler = StandardScaler()
                scaler.fit(feat_train)
                self.feat_full = scaler.transform(self.x)
                self.feat_full = torch.from_numpy(self.feat_full).float()
        if norm and dataset in ['cora', 'citeseer', 'pubmed']:
            self.feat_full = F.normalize(self.feat_full, p=1, dim=1)
        self.idx_train, self.idx_val, self.idx_test = data.idx_train, data.idx_val, data.idx_test
        # self.nclass = max(self.labels_full).item() + 1
        self.labels_full = self.labels_full.reshape(-1)

        self.adj_train = self.adj_full[np.ix_(self.idx_train, self.idx_train)]
        self.adj_val = self.adj_full[np.ix_(self.idx_val, self.idx_val)]
        self.adj_test = self.adj_full[np.ix_(self.idx_test, self.idx_test)]

        self.labels_train = self.labels_full[self.idx_train]
        self.labels_val = self.labels_full[self.idx_val]
        self.labels_test = self.labels_full[self.idx_test]

        self.feat_train = self.feat_full[self.idx_train]
        self.feat_val = self.feat_full[self.idx_val]
        self.feat_test = self.feat_full[self.idx_test]

        # self.node_year = data.node_year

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
        if hasattr(data, 'x'):
            self.x = data.x
            self.y = data.y
            self.feat_full = data.x
            self.labels_full = data.y
            self.adj_full = ei2csr(data.edge_index, data.x.shape[0])
            self.edge_index = data.edge_index
            self.sparse_adj = SparseTensor.from_edge_index(data.edge_index)
        # saint format use feat,labels,adj
        elif hasattr(data, 'feat_full'):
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
                self.class_dict['class_%s' % i] = (self.labels_train == i)
        idx = np.arange(len(self.labels_train))
        idx = idx[self.class_dict['class_%s' % c]]
        return np.random.permutation(idx)[:num]

    def retrieve_class_sampler(self, c, adj, args, num=256):
        if self.class_dict2 is None:
            self.class_dict2 = {}
            for i in range(self.nclass):
                if args.setting == 'trans':
                    idx = self.idx_train[self.labels_train == i]
                else:
                    idx = np.arange(len(self.labels_train))[self.labels_train == i]
                self.class_dict2[i] = idx

        if args.nlayers == 1:
            sizes = [15]
        if args.nlayers == 2:
            if args.dataset in ['reddit', 'flickr']:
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
                self.samplers.append(NeighborSampler(adj,
                                                     node_idx=node_idx,
                                                     sizes=sizes, batch_size=num,
                                                     num_workers=8, return_e_id=False,
                                                     num_nodes=adj.size(0),
                                                     shuffle=True))
        batch = np.random.permutation(self.class_dict2[c])[:num]
        out = self.samplers[c].sample(batch.astype(np.int64))
        return out

    def reset(self):
        self.samplers = None
        self.class_dict2 = None
        self.labels_syn, self.feat_syn, self.adj_syn = None, None, None

    def flip_labels_in_class(self, target_class, flip_ratio=0.1):
        """
        Flip a portion of labels within a specific class to another class.
        
        Parameters
        ----------
        target_class : int
            The class whose labels will be flipped
        flip_ratio : float
            The ratio of labels to flip within the target class
        """
        # Get indices of the target class in training set
        target_indices = torch.where(self.labels_train == target_class)[0]
        
        print(f"Flipping {flip_ratio * 100}% of class {target_class} nodes")
        print(f"Found {len(target_indices)} nodes of class {target_class}")
        
        num_to_flip = int(len(target_indices) * flip_ratio)
        print(f"Will flip {num_to_flip} nodes")
        
        if num_to_flip == 0:
            print("No nodes to flip")
            return
            
        # Randomly select indices to flip
        self.flipped_indices = np.random.choice(target_indices, num_to_flip, replace=False)
        
        # Get all possible classes except the target class
        other_classes = torch.unique(self.labels_train)
        other_classes = other_classes[other_classes != target_class]
        
        # Store original label information
        self.original_labels = {}
        
        # For each selected index, randomly assign a new class
        print(f"Flipping {num_to_flip} nodes from class {target_class} to other classes")
        for idx in self.flipped_indices:
            # Store original label
            self.original_labels[int(idx)] = int(target_class)
            
            # Assign new label
            new_class = np.random.choice(other_classes)
            self.labels_train[idx] = new_class
            
            # Output first few flipped indices for debugging
            if len(self.original_labels) <= 5:
                print(f"  Flipped node {idx} from class {target_class} to class {new_class}")
        
        # Store the full graph indices of flipped nodes for easier reference
        self.global_flipped_indices = self.idx_train[self.flipped_indices]
        print(f"Global indices of first few flipped nodes: {self.global_flipped_indices[:5].tolist()}")
            
        # Update the full labels to maintain consistency
        self.labels_full[self.idx_train] = self.labels_train

    def remove_corrupted_synthetic_nodes(self, reduced_graph):
        """
        Remove synthetic nodes that correspond to corrupted nodes in the original graph.
        
        Uses a threshold approach - only removes synthetic nodes when over 50% of their
        connections are to corrupted nodes.
        
        Parameters
        ----------
        reduced_graph : object
            The reduced graph containing synthetic nodes
            
        Returns
        -------
        reduced_graph : object
            The reduced graph with corrupted synthetic nodes removed
        """
        # If no labels were flipped, return the graph unchanged
        if not hasattr(self, 'flipped_indices'):
            print("No flipped indices found. No synthetic nodes will be removed.")
            return reduced_graph
            
        # Convert training set indices to indices in the full graph
        original_flipped_indices = self.idx_train[self.flipped_indices]
        print(f"Original flipped node indices: {original_flipped_indices.tolist()}")
        print(f"Total number of flipped nodes: {len(original_flipped_indices)}")
        
        # Convert flipped indices to a set for faster lookups
        # Handle both tensor and numpy array types
        if isinstance(original_flipped_indices, torch.Tensor):
            flipped_set = set(original_flipped_indices.cpu().tolist())
        else:
            flipped_set = set(original_flipped_indices.tolist() if hasattr(original_flipped_indices, 'tolist') else original_flipped_indices)
        print(f"Flipped indices set: {flipped_set}")
        
        # The original class of flipped nodes (class 0 in train_flip.py)
        original_class = 0
        print(f"Original class of flipped nodes: {original_class}")
        
        # Threshold for corruption - only remove if more than 50% corrupt
        CORRUPTION_THRESHOLD = 0.5
        
        synthetic_to_remove = []
        
        # Check if we have an assignment matrix
        if hasattr(reduced_graph, 'assignment'):
            print(f"Assignment matrix shape: {reduced_graph.assignment.shape}")
            
            # Compare the graph nodes with flipped nodes
            print(f"First few flipped nodes: {sorted(list(flipped_set))[:10]}")
            
            # Print some debug info about the assignment matrix
            print(f"Assignment matrix example values (first row): {reduced_graph.assignment[0].nonzero().cpu().tolist() if isinstance(reduced_graph.assignment[0].nonzero(), torch.Tensor) else reduced_graph.assignment[0].nonzero().tolist()}")
            
            # For each synthetic node, calculate corruption ratio
            for i in range(reduced_graph.assignment.shape[0]):
                # Only consider nodes of the original class (class 0)
                if reduced_graph.labels_syn[i].item() == original_class:
                    # Get the indices of non-zero assignments
                    nonzero_result = torch.where(reduced_graph.assignment[i] > 0)[0]
                    if isinstance(nonzero_result, torch.Tensor):
                        connected_indices = nonzero_result.cpu().tolist()
                    else:
                        connected_indices = nonzero_result.tolist() if hasattr(nonzero_result, 'tolist') else list(nonzero_result)
                    
                    # Print connected indices for debugging
                    if i < 5:
                        print(f"  Synthetic node {i} connected to original nodes: {connected_indices[:10]}...")
                    
                    # DEBUG: Check specific connections
                    connected_set = set(connected_indices)
                    overlap = connected_set.intersection(flipped_set)
                    
                    # Count how many of these are flipped nodes
                    corrupt_connections = len(overlap)
                    
                    # Calculate corruption ratio
                    if len(connected_indices) > 0:
                        corruption_ratio = corrupt_connections / len(connected_indices)
                    else:
                        corruption_ratio = 0.0
                    
                    # Debug output to see exactly what's being checked
                    if i < 5:
                        print(f"  Connected set: {set(connected_indices)}")
                        print(f"  Overlap with flipped: {overlap}")
                        print(f"  Corrupt connections: {corrupt_connections}/{len(connected_indices)}")
                    
                    # If over threshold, mark for removal
                    if corruption_ratio >= CORRUPTION_THRESHOLD:
                        synthetic_to_remove.append(i)
                        print(f"  Synthetic node {i} has corruption ratio {corruption_ratio:.2f} (above threshold)")
                    else:
                        print(f"  Synthetic node {i} has corruption ratio {corruption_ratio:.2f} (below threshold)")
                        if i < 5 and corrupt_connections > 0:
                            # Show exactly which connected nodes are flipped
                            flipped_connections = list(overlap)
                            print(f"    Flipped connections: {flipped_connections}")
        else:
            print("No assignment matrix found, using class-based approach with threshold")
            # For class-based approach, check what percentage of class 0 nodes were flipped
            class_0_indices = torch.where(self.labels_train == original_class)[0]
            flipped_count = len(self.flipped_indices)
            total_class_0 = len(class_0_indices)
            
            # Calculate corruption ratio for the entire class
            class_corruption_ratio = flipped_count / total_class_0
            print(f"Class 0 corruption ratio: {class_corruption_ratio:.2f} ({flipped_count}/{total_class_0})")
            
            # If class corruption ratio is over threshold, remove all synthetic nodes of that class
            if class_corruption_ratio >= CORRUPTION_THRESHOLD:
                synthetic_to_remove = torch.where(reduced_graph.labels_syn == original_class)[0].tolist()
                print(f"Class-wide corruption ratio {class_corruption_ratio:.2f} is above threshold")
                print(f"Removing all {len(synthetic_to_remove)} synthetic nodes of class {original_class}")
            else:
                print(f"Class-wide corruption ratio {class_corruption_ratio:.2f} is below threshold")
                print(f"No synthetic nodes will be removed")
        
        # Remove the synthetic nodes and update the reduced graph
        if synthetic_to_remove:
            keep_indices = [i for i in range(reduced_graph.feat_syn.shape[0]) 
                          if i not in synthetic_to_remove]
            
            # Store stats before removal
            num_before = reduced_graph.feat_syn.shape[0]
            
            # Update all relevant attributes in the reduced graph
            reduced_graph.feat_syn = reduced_graph.feat_syn[keep_indices]
            reduced_graph.labels_syn = reduced_graph.labels_syn[keep_indices]
            reduced_graph.adj_syn = reduced_graph.adj_syn[keep_indices][:, keep_indices]
            if hasattr(reduced_graph, 'assignment'):
                reduced_graph.assignment = reduced_graph.assignment[keep_indices]
            
            # Report stats after removal
            num_after = reduced_graph.feat_syn.shape[0]
            print(f"Removed {num_before - num_after} synthetic nodes out of {num_before} ({(num_before - num_after)/num_before*100:.2f}%)")
        else:
            print("No synthetic nodes meet the corruption threshold for removal.")
                
        return reduced_graph


class LargeDataLoader(nn.Module):
    def __init__(self, name='Flickr', split='train', batch_size=200, split_method='kmeans'):
        super(LargeDataLoader, self).__init__()
        path = osp.join('../../data')
        if name in ['ogbn-arxiv']:
            dataset = DataGraphSAINT(root=path, dataset=name)
            dataset.num_classes = 40
            data = dataset[0]
            self.n, self.dim = data.feat_full.shape
            labels = data.labels_full
            features = to_tensor(data.feat_full)
            edge_index = csr2ei(data.adj_full)
            values = torch.ones(edge_index.shape[1])
            Adj = torch.sparse_coo_tensor(edge_index, values, torch.Size([self.n, self.n]))
            sparse_eye = torch.sparse_coo_tensor(torch.arange(self.n).repeat(2, 1), torch.ones(self.n),
                                                 (self.n, self.n))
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
            if name == 'flickr':
                from torch_geometric.datasets import Flickr as DataSet
            elif name == 'reddit':
                from torch_geometric.datasets import Reddit2 as DataSet

            Dataset = DataSet(root=path + f'/{name}')
            self.n, self.dim = Dataset[0].x.shape
            mask = split + '_mask'
            features = Dataset[0].x
            labels = Dataset[0].y
            edge_index = Dataset[0].edge_index

            values = torch.ones(edge_index.shape[1])
            Adj = torch.sparse_coo_tensor(edge_index, values, torch.Size([self.n, self.n]))
            sparse_eye = torch.sparse_coo_tensor(torch.arange(self.n).repeat(2, 1), torch.ones(self.n),
                                                 (self.n, self.n))
            self.Adj = Adj + sparse_eye
            features = self.normalize_data(features)
            # features      = self.GCF(self.Adj, features, k=2)
            self.split_idx = torch.where(Dataset[0][mask])[0]
            self.n_split = len(self.split_idx)
            self.k = torch.round(torch.tensor(self.n_split / batch_size)).to(torch.int)

            # Masked Adjacency Matrix
            optor_index = torch.cat(
                (self.split_idx.reshape(1, self.n_split), torch.tensor(range(self.n_split)).reshape(1, self.n_split)),
                dim=0)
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
        if self.split_method == 'kmeans':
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

        optor_index = torch.cat((idx_raw.reshape(1, n_idx), torch.tensor(range(n_idx)).reshape(1, n_idx)), dim=0)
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
    def __init__(self, dataset_name='ogbn-arxiv', split='train', batch_size=5000, split_method='kmeans'):
        super(OgbDataLoader, self).__init__()


class DataGraphSAINT:
    '''datasets used in GraphSAINT paper'''

    def __init__(self, root, dataset, **kwargs):
        import gdown
        #dataset = dataset.replace('-', '_')
        dataset_str = root + '/' + dataset + '/raw/'
        if not osp.exists(dataset_str): 
            os.makedirs(dataset_str)
            print('Downloading dataset')
            url = 'https://drive.google.com/drive/folders/1VDobXR5KqKoov6WhYXFMwH4rN0FMnVOa'  # Change this to your actual folder URL
            downloaded_folder = gdown.download_folder(url=url, output=dataset_str, quiet=False)
            if downloaded_folder and osp.isdir(downloaded_folder):
                # Recursively move all files from downloaded_folder (and any nested directories) to dataset_str
                for root, dirs, files in os.walk(downloaded_folder):
                    for file in files:
                        src_file = osp.join(root, file)
                        dst_file = osp.join(dataset_str, file)
                        print(f"Moving {src_file} to {dst_file}")
                        shutil.move(src_file, dst_file)
                shutil.rmtree(downloaded_folder)
        #  if dataset == 'ogbn_arxiv':
        self.adj_full = sp.load_npz(dataset_str + 'adj_full.npz')
        self.adj_full = self.adj_full + self.adj_full.T
        self.adj_full[self.adj_full > 1] = 1

        self.num_nodes = self.adj_full.shape[0]

        role = json.load(open(dataset_str + 'role.json', 'r'))
        self.idx_train = role['tr']
        self.idx_test = role['te']
        self.idx_val = role['va']
        self.train_mask = index_to_mask(self.idx_train, self.num_nodes)
        self.test_mask = index_to_mask(self.idx_test, self.num_nodes)
        self.val_mask = index_to_mask(self.idx_val, self.num_nodes)

        self.feat_full = np.load(dataset_str + 'feats.npy')
        # ---- normalize feat ----

        class_map = json.load(open(dataset_str + 'class_map.json', 'r'))
        self.labels_full = to_tensor(label=self.process_labels(class_map))

        # load node_year attribute
        # self.node_year = pd.read_csv(dataset_str + 'node_year.csv', header=None)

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

def remove_class0_nodes_and_clusters(data, threshold=0.2):
    """
    Removes a portion of nodes belonging to class 0 and also removes corresponding
    condensed nodes (clusters) if the percentage of nodes removed from that cluster
    exceeds the threshold.
    
    Args:
        data: The graph data object containing node features, labels, and assignment matrix
        threshold: The threshold (default 0.2) for removing a cluster if >= threshold 
                   of its nodes are removed
    
    Returns:
        Modified data object with nodes and clusters removed
    """
    # Check if necessary attributes exist
    if not hasattr(data, 'labels_train') or not hasattr(data, 'assignment'):
        raise ValueError("Data object must have 'labels_train' and 'assignment' attributes")
    
    # Find nodes of class 0
    class0_mask = data.labels_train == 0
    class0_indices = torch.where(class0_mask)[0]
    
    if len(class0_indices) == 0:
        print("No nodes of class 0 found")
        return data
    
    # Randomly select half of class 0 nodes to remove
    num_to_remove = len(class0_indices) // 2
    indices_to_remove = class0_indices[:num_to_remove]
    
    print(f"Removing {num_to_remove} nodes from class 0 (out of {len(class0_indices)} total class 0 nodes)")
    
    # Create a mask for nodes to keep
    keep_mask = torch.ones(len(data.labels_train), dtype=torch.bool, device=data.labels_train.device)
    keep_mask[indices_to_remove] = False
    
    # Identify clusters that need to be removed
    condensed_nodes_to_remove = []
    
    # Get the assignment matrix (should be [num_condensed_nodes, num_original_nodes])
    assignment = data.assignment
    
    # For each condensed node (row in assignment matrix)
    for i in range(assignment.shape[0]):
        # Get original nodes assigned to this condensed node
        assigned_nodes = torch.where(assignment[i] > 0)[0]
        
        # Count how many of these nodes are being removed
        removed_count = (~keep_mask[assigned_nodes]).sum().item()
        
        # Calculate percentage of nodes removed
        if len(assigned_nodes) > 0:
            removal_percentage = removed_count / len(assigned_nodes)
            
            # If percentage exceeds threshold, mark this condensed node for removal
            if removal_percentage >= threshold:
                condensed_nodes_to_remove.append(i)
                print(f"Condensed node {i} will be removed: {removal_percentage:.2f} of its nodes were removed")
    
    # Create a mask for condensed nodes to keep
    keep_condensed_mask = torch.ones(data.feat_syn.shape[0], dtype=torch.bool, device=data.feat_syn.device)
    keep_condensed_mask[condensed_nodes_to_remove] = False
    
    # Update the data object
    # 1. Update original nodes
    data.feat_train = data.feat_train[keep_mask]
    data.labels_train = data.labels_train[keep_mask]
    
    # 2. Update condensed nodes
    data.feat_syn = data.feat_syn[keep_condensed_mask]
    data.labels_syn = data.labels_syn[keep_condensed_mask]
    data.adj_syn = data.adj_syn[keep_condensed_mask][:, keep_condensed_mask]
    
    # 3. Update assignment matrix
    data.assignment = data.assignment[keep_condensed_mask][:, keep_mask]
    
    print(f"Removed {num_to_remove} class 0 nodes and {len(condensed_nodes_to_remove)} condensed nodes")
    
    return data

def find_clusters_for_flipped_nodes(data, flipped_indices):
    """
    Finds the synthetic node (cluster center) for each flipped node.
    
    Args:
        data: The graph data object containing the assignment matrix
        flipped_indices: Indices of the flipped nodes in the training set
    
    Returns:
        Dictionary mapping each flipped node index to its corresponding synthetic node(s)
    """
    if not hasattr(data, 'assignment'):
        raise ValueError("Data object must have an 'assignment' attribute")
    
    # Convert flipped_indices to tensor if it's not already
    if not isinstance(flipped_indices, torch.Tensor):
        flipped_indices = torch.tensor(flipped_indices, device=data.assignment.device)
    
    # Dictionary to store the mapping: flipped_node_idx -> [synthetic_node_indices]
    flipped_to_synthetic = {}
    
    # For each flipped node
    for idx in flipped_indices:
        idx_int = idx.item() if isinstance(idx, torch.Tensor) else idx
        
        # Find which synthetic nodes have this node in their cluster
        # Column idx in the assignment matrix corresponds to the original node
        synthetic_nodes = []
        
        # Check if idx is within bounds
        if idx_int < data.assignment.shape[1]:
            # Find which synthetic nodes (rows) have non-zero assignments for this node (column)
            for syn_idx in range(data.assignment.shape[0]):
                if data.assignment[syn_idx, idx_int] > 0:
                    synthetic_nodes.append(syn_idx)
            
            flipped_to_synthetic[idx_int] = synthetic_nodes
        else:
            print(f"Node index {idx_int} is out of bounds for assignment matrix with {data.assignment.shape[1]} columns")
    
    return flipped_to_synthetic

def summarize_flipped_nodes_clusters(data):
    """
    Provides a summary of which clusters contain flipped nodes and how many
    flipped nodes are in each cluster.
    
    Args:
        data: The graph data object with flipped nodes and assignment matrix
    
    Returns:
        Dictionary mapping synthetic node indices to counts of flipped nodes
    """
    if not hasattr(data, 'flipped_indices') or not hasattr(data, 'assignment'):
        print("Data object must have 'flipped_indices' and 'assignment' attributes")
        return {}
    
    # Get the mapping of flipped nodes to synthetic nodes
    flipped_to_synthetic = find_clusters_for_flipped_nodes(data, data.flipped_indices)
    
    # Count how many flipped nodes are in each synthetic node
    synthetic_node_counts = {}
    for flipped_idx, syn_nodes in flipped_to_synthetic.items():
        for syn_idx in syn_nodes:
            if syn_idx not in synthetic_node_counts:
                synthetic_node_counts[syn_idx] = 0
            synthetic_node_counts[syn_idx] += 1
    
    # Print summary
    print(f"Found {len(flipped_to_synthetic)} flipped nodes assigned to {len(synthetic_node_counts)} synthetic nodes")
    
    # Sort synthetic nodes by number of flipped nodes
    sorted_syn_nodes = sorted(synthetic_node_counts.items(), key=lambda x: x[1], reverse=True)
    
    for syn_idx, count in sorted_syn_nodes:
        # Get total nodes in this cluster
        if hasattr(data, 'assignment'):
            total_nodes = (data.assignment[syn_idx] > 0).sum().item()
            percentage = count / total_nodes * 100
            print(f"Synthetic node {syn_idx}: {count}/{total_nodes} flipped nodes ({percentage:.2f}%)")
        else:
            print(f"Synthetic node {syn_idx}: {count} flipped nodes")
    
    return synthetic_node_counts

def print_flipped_nodes_cluster_mapping(data):
    """
    Prints the mapping of each flipped node to its corresponding synthetic node(s).
    
    Args:
        data: The graph data object with flipped nodes and assignment matrix
    """
    if not hasattr(data, 'flipped_indices') or not hasattr(data, 'assignment'):
        print("Data object must have 'flipped_indices' and 'assignment' attributes")
        return
    
    # Get the mapping of flipped nodes to synthetic nodes
    flipped_to_synthetic = find_clusters_for_flipped_nodes(data, data.flipped_indices)
    
    # Print the mapping
    print("Mapping of flipped nodes to synthetic nodes:")
    for flipped_idx, syn_nodes in sorted(flipped_to_synthetic.items()):
        print(f"Flipped node {flipped_idx} → Synthetic node(s): {syn_nodes}")

def analyze_all_synthetic_nodes(data):
    """
    Analyzes all synthetic nodes and their connections to the original nodes,
    with special attention to flipped nodes.
    
    Args:
        data: The graph data object with assignment matrix and flipped_indices
    
    Returns:
        Dictionary containing detailed analysis of each synthetic node
    """
    if not hasattr(data, 'assignment'):
        print("Data object must have an 'assignment' attribute")
        return {}
        
    has_flipped = hasattr(data, 'flipped_indices')
    if has_flipped:
        # Convert flipped_indices to a set for faster lookups
        if isinstance(data.flipped_indices, torch.Tensor):
            flipped_set = set(data.flipped_indices.cpu().tolist())
        else:
            flipped_set = set(data.flipped_indices.tolist() if hasattr(data.flipped_indices, 'tolist') else data.flipped_indices)
    else:
        flipped_set = set()
        
    # Dictionary to store analysis results for each synthetic node
    synthetic_node_analysis = {}
    
    # For each synthetic node
    for i in range(data.assignment.shape[0]):
        # Get the original nodes assigned to this synthetic node
        nonzero_result = torch.where(data.assignment[i] > 0)[0]
        if isinstance(nonzero_result, torch.Tensor):
            connected_indices = nonzero_result.cpu().tolist()
        else:
            connected_indices = nonzero_result.tolist() if hasattr(nonzero_result, 'tolist') else list(nonzero_result)
        
        # Convert to set for intersection operations
        connected_set = set(connected_indices)
        
        # Count how many connected nodes are flipped
        if has_flipped:
            overlap = connected_set.intersection(flipped_set)
            corrupt_count = len(overlap)
            corrupt_ratio = corrupt_count / len(connected_indices) if connected_indices else 0
        else:
            overlap = set()
            corrupt_count = 0
            corrupt_ratio = 0
            
        # Get the label of this synthetic node
        label = data.labels_syn[i].item() if hasattr(data, 'labels_syn') else "unknown"
        
        # Store analysis for this synthetic node
        synthetic_node_analysis[i] = {
            'label': label,
            'connected_nodes_count': len(connected_indices),
            'connected_nodes': connected_indices,
            'flipped_nodes_count': corrupt_count,
            'flipped_nodes': list(overlap) if has_flipped else [],
            'corruption_ratio': corrupt_ratio
        }
        
    return synthetic_node_analysis

def analyze_assignment_matrix(data, print_details=True):
    """
    Performs a comprehensive analysis of the assignment matrix structure in both directions:
    1. How many original nodes each synthetic node is connected to
    2. How many synthetic nodes each original node is connected to
    
    Args:
        data: The graph data object with the assignment matrix
        print_details: Whether to print detailed statistics
        
    Returns:
        Dictionary with statistics about the assignment matrix
    """
    if not hasattr(data, 'assignment'):
        print("Data object must have an 'assignment' attribute")
        return {}
        
    # Get assignment matrix dimensions
    num_synthetic, num_original = data.assignment.shape
    
    # Analysis results
    stats = {
        'synthetic_to_original': {
            'connections': [],  # List of connection counts for each synthetic node
            'min': 0,
            'max': 0,
            'mean': 0,
            'counts': {}  # Distribution of connection counts
        },
        'original_to_synthetic': {
            'connections': [],  # List of connection counts for each original node
            'min': 0,
            'max': 0,
            'mean': 0,
            'counts': {}  # Distribution of connection counts
        },
        'matrix_info': {
            'num_synthetic': num_synthetic,
            'num_original': num_original,
            'density': 0,
            'total_connections': 0
        }
    }
    
    # 1. Analyze synthetic → original connections
    synthetic_connections = []
    for i in range(num_synthetic):
        # Get count of original nodes this synthetic node is connected to
        connections = (data.assignment[i] > 0).sum().item()
        synthetic_connections.append(connections)
        
        # Update distribution count
        if connections not in stats['synthetic_to_original']['counts']:
            stats['synthetic_to_original']['counts'][connections] = 0
        stats['synthetic_to_original']['counts'][connections] += 1
    
    stats['synthetic_to_original']['connections'] = synthetic_connections
    stats['synthetic_to_original']['min'] = min(synthetic_connections)
    stats['synthetic_to_original']['max'] = max(synthetic_connections)
    stats['synthetic_to_original']['mean'] = sum(synthetic_connections) / num_synthetic
    
    # 2. Analyze original → synthetic connections
    original_connections = []
    for j in range(num_original):
        # Get count of synthetic nodes this original node is connected to
        connections = (data.assignment[:, j] > 0).sum().item()
        original_connections.append(connections)
        
        # Update distribution count
        if connections not in stats['original_to_synthetic']['counts']:
            stats['original_to_synthetic']['counts'][connections] = 0
        stats['original_to_synthetic']['counts'][connections] += 1
    
    stats['original_to_synthetic']['connections'] = original_connections
    stats['original_to_synthetic']['min'] = min(original_connections)
    stats['original_to_synthetic']['max'] = max(original_connections)
    stats['original_to_synthetic']['mean'] = sum(original_connections) / num_original
    
    # 3. Calculate matrix statistics
    total_connections = sum(synthetic_connections)
    stats['matrix_info']['total_connections'] = total_connections
    stats['matrix_info']['density'] = total_connections / (num_synthetic * num_original)
    
    # Print detailed information if requested
    if print_details:
        print("\n=== ASSIGNMENT MATRIX ANALYSIS ===")
        print(f"Matrix shape: {num_synthetic} synthetic nodes × {num_original} original nodes")
        print(f"Total connections: {total_connections}")
        print(f"Matrix density: {stats['matrix_info']['density']*100:.4f}%")
        
        print("\n--- Synthetic → Original Connections ---")
        print(f"Each synthetic node connects to {stats['synthetic_to_original']['mean']:.2f} original nodes on average")
        print(f"Min connections: {stats['synthetic_to_original']['min']}, Max connections: {stats['synthetic_to_original']['max']}")
        print("Distribution:")
        for count, num_nodes in sorted(stats['synthetic_to_original']['counts'].items()):
            print(f"  {count} connections: {num_nodes} synthetic nodes ({num_nodes/num_synthetic*100:.2f}%)")
        
        print("\n--- Original → Synthetic Connections ---")
        print(f"Each original node connects to {stats['original_to_synthetic']['mean']:.2f} synthetic nodes on average")
        print(f"Min connections: {stats['original_to_synthetic']['min']}, Max connections: {stats['original_to_synthetic']['max']}")
        print("Distribution:")
        for count, num_nodes in sorted(stats['original_to_synthetic']['counts'].items()):
            print(f"  {count} connections: {num_nodes} original nodes ({num_nodes/num_original*100:.2f}%)")
            
        # Print examples of synthetic nodes with different connection counts
        print("\n--- Examples of Synthetic Nodes ---")
        conn_types = sorted(stats['synthetic_to_original']['counts'].keys())
        for conn_type in conn_types[:5]:  # Show examples for up to 5 different connection counts
            indices = [i for i, count in enumerate(synthetic_connections) if count == conn_type]
            if indices:
                example_idx = indices[0]
                original_indices = torch.where(data.assignment[example_idx] > 0)[0].cpu().tolist()
                print(f"Synthetic node {example_idx} connects to {conn_type} original nodes: {original_indices[:10]}" + 
                      ("..." if len(original_indices) > 10 else ""))
                
        # Print examples of original nodes with different connection counts
        print("\n--- Examples of Original Nodes ---")
        conn_types = sorted(stats['original_to_synthetic']['counts'].keys())
        for conn_type in conn_types[:5]:  # Show examples for up to 5 different connection counts
            indices = [i for i, count in enumerate(original_connections) if count == conn_type]
            if indices:
                example_idx = indices[0]
                synthetic_indices = torch.where(data.assignment[:, example_idx] > 0)[0].cpu().tolist()
                print(f"Original node {example_idx} connects to {conn_type} synthetic nodes: {synthetic_indices}")
                
    return stats

def print_synthetic_node_analysis(analysis, detailed=False, limit=None):
    """
    Prints the analysis of synthetic nodes.
    
    Args:
        analysis: Dictionary from analyze_all_synthetic_nodes
        detailed: Whether to print detailed information about each node
        limit: Maximum number of nodes to print (None for all)
    """
    if not analysis:
        print("No analysis data available")
        return
        
    # Count synthetic nodes by label
    label_counts = {}
    for node_id, info in analysis.items():
        label = info['label']
        if label not in label_counts:
            label_counts[label] = {'total': 0, 'with_flipped': 0}
        label_counts[label]['total'] += 1
        if info['flipped_nodes_count'] > 0:
            label_counts[label]['with_flipped'] += 1
    
    # Print summary by label
    print("\n=== Synthetic Node Analysis Summary ===")
    print(f"Total synthetic nodes: {len(analysis)}")
    print("\nBreakdown by label:")
    for label, counts in sorted(label_counts.items()):
        if counts['with_flipped'] > 0:
            print(f"  Label {label}: {counts['total']} nodes total, {counts['with_flipped']} contain flipped nodes ({counts['with_flipped']/counts['total']*100:.2f}%)")
        else:
            print(f"  Label {label}: {counts['total']} nodes total, none contain flipped nodes")
    
    # Count nodes with different corruption ratios
    corruption_brackets = {
        '0%': 0,
        '0-25%': 0,
        '25-50%': 0,
        '50-75%': 0,
        '75-100%': 0,
        '100%': 0
    }
    
    for node_id, info in analysis.items():
        ratio = info['corruption_ratio']
        if ratio == 0:
            corruption_brackets['0%'] += 1
        elif ratio <= 0.25:
            corruption_brackets['0-25%'] += 1
        elif ratio <= 0.5:
            corruption_brackets['25-50%'] += 1
        elif ratio <= 0.75:
            corruption_brackets['50-75%'] += 1
        elif ratio < 1.0:
            corruption_brackets['75-100%'] += 1
        else:
            corruption_brackets['100%'] += 1
    
    # Print corruption ratio breakdown
    print("\nCorruption ratio breakdown:")
    for bracket, count in corruption_brackets.items():
        if count > 0:
            print(f"  {bracket}: {count} nodes ({count/len(analysis)*100:.2f}%)")
    
    # Print detailed information for each synthetic node
    if detailed:
        print("\n=== Detailed Synthetic Node Analysis ===")
        nodes_to_print = list(analysis.keys())
        
        # If limit is specified, select a representative sample across different sizes
        if limit is not None and limit < len(nodes_to_print):
            # Sort nodes by number of connections
            nodes_by_size = sorted(analysis.items(), key=lambda x: x[1]['connected_nodes_count'])
            
            # Take samples from different size brackets
            sampled_nodes = []
            bracket_size = len(nodes_by_size) // min(5, limit)
            
            for i in range(0, len(nodes_by_size), bracket_size):
                bracket = nodes_by_size[i:i+bracket_size]
                # Take at least one sample from each bracket
                sampled_nodes.extend([node_id for node_id, _ in bracket[:max(1, limit//5)]])
            
            # Ensure we don't exceed the limit
            nodes_to_print = sampled_nodes[:limit]
        
        # Keep track of connection counts for summary
        connection_counts = []
        
        for node_id in nodes_to_print:
            info = analysis[node_id]
            connection_counts.append(info['connected_nodes_count'])
            
            print(f"\nSynthetic node {node_id} (label {info['label']}):")
            print(f"  Connected to {info['connected_nodes_count']} original nodes")
            
            # Print a sample of connected nodes, not just the count
            if info['connected_nodes_count'] > 0:
                sample_size = min(10, info['connected_nodes_count'])
                print(f"  Sample of connected original nodes: {info['connected_nodes'][:sample_size]}" + 
                      ("..." if info['connected_nodes_count'] > sample_size else ""))
            
            print(f"  Contains {info['flipped_nodes_count']} flipped nodes ({info['corruption_ratio']*100:.2f}%)")
            
            if info['flipped_nodes_count'] > 0:
                # Print a sample of flipped nodes
                sample_size = min(10, info['flipped_nodes_count'])
                print(f"  Sample of flipped nodes: {info['flipped_nodes'][:sample_size]}" + 
                      ("..." if info['flipped_nodes_count'] > sample_size else ""))
        
        # Print connection count statistics
        if connection_counts:
            print("\nConnection statistics for displayed nodes:")
            print(f"  Min: {min(connection_counts)}, Max: {max(connection_counts)}, Avg: {sum(connection_counts)/len(connection_counts):.2f}")
                
    return

def remove_corrupted_synthetic_nodes_with_analysis(reduced_graph, threshold=0.5, verbose=True):
    """
    Remove synthetic nodes that correspond to corrupted nodes in the original graph
    and provide detailed analysis.
    
    Parameters
    ----------
    reduced_graph : object
        The reduced graph containing synthetic nodes
    threshold : float
        The threshold for removing synthetic nodes (default 0.5)
    verbose : bool
        Whether to print detailed analysis (default True)
            
    Returns
    -------
    reduced_graph : object
        The reduced graph with corrupted synthetic nodes removed
    analysis : dict
        Detailed analysis of all synthetic nodes
    """
    # Analyze all synthetic nodes first
    analysis = analyze_all_synthetic_nodes(reduced_graph)
    
    if verbose:
        print_synthetic_node_analysis(analysis, detailed=True)
    
    # Identify synthetic nodes to remove based on the threshold
    synthetic_to_remove = [
        node_id for node_id, info in analysis.items() 
        if info['corruption_ratio'] >= threshold
    ]
    
    # Remove the synthetic nodes if any were found
    if synthetic_to_remove:
        # Create a mask for nodes to keep
        keep_indices = [i for i in range(reduced_graph.feat_syn.shape[0]) 
                       if i not in synthetic_to_remove]
        
        # Store stats before removal
        num_before = reduced_graph.feat_syn.shape[0]
        
        # Update all relevant attributes in the reduced graph
        reduced_graph.feat_syn = reduced_graph.feat_syn[keep_indices]
        reduced_graph.labels_syn = reduced_graph.labels_syn[keep_indices]
        reduced_graph.adj_syn = reduced_graph.adj_syn[keep_indices][:, keep_indices]
        if hasattr(reduced_graph, 'assignment'):
            reduced_graph.assignment = reduced_graph.assignment[keep_indices]
        
        # Report stats after removal
        num_after = reduced_graph.feat_syn.shape[0]
        print(f"Removed {num_before - num_after} synthetic nodes out of {num_before} ({(num_before - num_after)/num_before*100:.2f}%)")
        
        # List the node IDs that were removed
        print(f"Removed synthetic nodes: {sorted(synthetic_to_remove)}")
    else:
        print("No synthetic nodes meet the corruption threshold for removal.")
    
    return reduced_graph, analysis

def remove_duplicate_synthetic_nodes(data):
    """
    Detects and removes duplicate synthetic nodes that connect to the same original nodes.
    
    Args:
        data: The graph data object with the assignment matrix
        
    Returns:
        Modified data object with duplicate synthetic nodes removed
    """
    if not hasattr(data, 'assignment'):
        print("Data object must have an 'assignment' attribute")
        return data
    
    # Get assignment matrix shape
    num_synthetic, num_original = data.assignment.shape
    print(f"Checking for duplicate synthetic nodes in {num_synthetic} total nodes")
    
    # Create a dictionary to store the connection pattern for each synthetic node
    connection_patterns = {}
    duplicates = []
    
    # For each synthetic node
    for i in range(num_synthetic):
        # Get connection pattern (which original nodes this synthetic node connects to)
        conn_mask = data.assignment[i] > 0
        
        # Convert to tuple for hashing
        if isinstance(conn_mask, torch.Tensor):
            pattern = tuple(conn_mask.cpu().numpy().tolist())
        else:
            pattern = tuple(conn_mask.tolist() if hasattr(conn_mask, 'tolist') else list(conn_mask))
        
        # Check if we've seen this pattern before
        if pattern in connection_patterns:
            # This is a duplicate
            original_node = connection_patterns[pattern]
            duplicates.append((i, original_node))
            print(f"Synthetic node {i} (label {data.labels_syn[i].item()}) is a duplicate of node {original_node} (label {data.labels_syn[original_node].item()})")
            
            # Get the connected original nodes for clarity
            connected_indices = torch.where(data.assignment[i] > 0)[0].cpu().tolist()
            print(f"  Both connect to original nodes: {connected_indices}")
        else:
            # First time seeing this pattern
            connection_patterns[pattern] = i
    
    # If no duplicates found, return the original data
    if not duplicates:
        print("No duplicate synthetic nodes found!")
        return data
    
    # Remove the duplicate synthetic nodes
    print(f"Found {len(duplicates)} duplicate synthetic nodes to remove")
    
    # Get the indices of nodes to remove (the second node in each duplicate pair)
    nodes_to_remove = [pair[0] for pair in duplicates]
    
    # Create a mask for nodes to keep
    keep_indices = [i for i in range(num_synthetic) if i not in nodes_to_remove]
    
    # Update all relevant attributes in the data object
    data.feat_syn = data.feat_syn[keep_indices]
    data.labels_syn = data.labels_syn[keep_indices]
    data.adj_syn = data.adj_syn[keep_indices][:, keep_indices]
    data.assignment = data.assignment[keep_indices]
    
    print(f"Removed {len(nodes_to_remove)} duplicate synthetic nodes. {len(keep_indices)} nodes remaining.")
    
    return data
