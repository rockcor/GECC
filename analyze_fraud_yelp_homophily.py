import torch
import dgl
import numpy as np
import scipy.sparse as sp
from collections import defaultdict
from dgl.data import FraudDataset

def edge_index_to_adj_matrix(edge_index, num_nodes):
    """
    Convert edge_index tensor to scipy sparse adjacency matrix.
    
    Parameters:
    -----------
    edge_index : torch.Tensor
        Edge index tensor of shape (2, num_edges)
    num_nodes : int
        Number of nodes in the graph
        
    Returns:
    --------
    adj_matrix : scipy.sparse.csr_matrix
        Sparse adjacency matrix
    """
    # Convert to numpy
    edge_index = edge_index.cpu().numpy()
    
    # Create sparse matrix
    row, col = edge_index
    data = np.ones(len(row))
    adj_matrix = sp.csr_matrix((data, (row, col)), shape=(num_nodes, num_nodes))
    
    # Make it symmetric (undirected graph)
    adj_matrix = adj_matrix + adj_matrix.T
    adj_matrix.data = np.ones(len(adj_matrix.data))  # Binarize
    
    return adj_matrix

def calculate_homophily(y, adj):
    """
    Calculate homophily as the fraction of edges connecting nodes of the same label.
    
    Parameters:
    -----------
    y : torch.Tensor
        Node labels
    adj : scipy.sparse.csr_matrix
        Adjacency matrix
        
    Returns:
    --------
    homophily : float
        Homophily value between 0 and 1
    """
    # Convert to numpy
    y = y.cpu().numpy()
    
    # Ensure y is a 1D array
    y = np.squeeze(y)
    
    # Get the indices of the non-zero entries in the adjacency matrix
    edge_indices = adj.nonzero()
    
    # Get the labels of the source and target nodes for each edge
    src_labels = y[edge_indices[0]]
    tgt_labels = y[edge_indices[1]]
    
    # Calculate the homophily as the fraction of edges connecting nodes of the same label
    same_label = src_labels == tgt_labels
    homophily = np.mean(same_label)
    
    return homophily

def calculate_node_homophily(edge_index, labels):
    """
    Calculate homophily for each node as the proportion of neighbors with the same label.
    
    Parameters:
    -----------
    edge_index : torch.Tensor
        Edge index tensor of shape (2, num_edges)
    labels : torch.Tensor
        Node labels tensor
        
    Returns:
    --------
    node_homophily : dict
        Dictionary mapping node indices to their homophily values
    avg_homophily : float
        Average homophily across all nodes
    """
    # Convert to numpy for easier processing
    edge_index = edge_index.cpu().numpy()
    labels = labels.cpu().numpy()
    
    # Create adjacency list
    adj_list = defaultdict(list)
    for i in range(edge_index.shape[1]):
        src, dst = edge_index[:, i]
        adj_list[src].append(dst)
        adj_list[dst].append(src)  # Undirected graph
    
    # Calculate homophily for each node
    node_homophily = {}
    total_homophily = 0
    total_nodes = 0
    
    for node in range(len(labels)):
        if node in adj_list:
            neighbors = adj_list[node]
            if neighbors:
                # Count neighbors with same label
                same_label_count = sum(1 for neighbor in neighbors if labels[neighbor] == labels[node])
                homophily = same_label_count / len(neighbors)
                node_homophily[node] = homophily
                total_homophily += homophily
                total_nodes += 1
            else:
                # Node with no neighbors
                node_homophily[node] = 0.0
                total_nodes += 1
        else:
            # Isolated node
            node_homophily[node] = 0.0
            total_nodes += 1
    
    avg_homophily = total_homophily / total_nodes if total_nodes > 0 else 0.0
    
    return node_homophily, avg_homophily

def analyze_fraud_yelp_homophily():
    """
    Analyze homophily for the FraudYelpDataset.
    """
    print("Loading FraudYelpDataset...")
    
    # Load the dataset
    dataset = FraudDataset('yelp', raw_dir='data')
    graph = dataset[0]
    num_classes = dataset.num_classes
    feat = graph.ndata['feature']
    label = graph.ndata['label']
    
    print(f"Dataset loaded successfully!")
    print(f"Number of nodes: {graph.num_nodes()}")
    print(f"Number of edges: {graph.num_edges()}")
    print(f"Number of classes: {num_classes}")
    print(f"Feature dimension: {feat.shape[1]}")
    
    # Get edge index from DGL graph (handle heterogeneous graphs)
    if graph.is_homogeneous:
        edge_index = torch.stack(graph.edges(), dim=0)
    else:
        # For heterogeneous graphs, get all edge types
        edge_types = graph.canonical_etypes
        edge_indices = []
        for etype in edge_types:
            src, dst, _ = graph.edges(form='all', etype=etype)
            edge_indices.append(torch.stack([src, dst], dim=0))
        edge_index = torch.cat(edge_indices, dim=1)
    
    # Convert to adjacency matrix for homophily calculation
    adj_matrix = edge_index_to_adj_matrix(edge_index, graph.num_nodes())
    
    # Calculate edge-based homophily
    print("Calculating edge-based homophily...")
    edge_homophily = calculate_homophily(label, adj_matrix)
    print(f"Edge-based homophily: {edge_homophily:.4f}")
    
    # Calculate node-based homophily
    print("Calculating node-based homophily...")
    node_homophily_dict, avg_node_homophily = calculate_node_homophily(edge_index, label)
    print(f"Average node homophily: {avg_node_homophily:.4f}")
    
    # Calculate homophily by class
    class_homophily = defaultdict(list)
    for node, homophily in node_homophily_dict.items():
        class_homophily[label[node].item()].append(homophily)
    
    print("\nHomophily by class:")
    for class_idx in sorted(class_homophily.keys()):
        class_name = "Legitimate" if class_idx == 0 else "Fraudulent"
        avg_class_homophily = np.mean(class_homophily[class_idx])
        print(f"  {class_name} (class {class_idx}): {avg_class_homophily:.4f} ({len(class_homophily[class_idx])} nodes)")
    
    # Calculate label distribution
    unique_labels, counts = torch.unique(label, return_counts=True)
    print(f"\nLabel distribution:")
    for label_val, count in zip(unique_labels, counts):
        class_name = "Legitimate" if label_val == 0 else "Fraudulent"
        percentage = (count / len(label)) * 100
        print(f"  {class_name} (class {label_val}): {count} nodes ({percentage:.2f}%)")
    
    # Calculate degree statistics (handle heterogeneous graphs)
    if graph.is_homogeneous:
        degrees = graph.in_degrees()
    else:
        # For heterogeneous graphs, calculate total degree across all edge types
        degrees = torch.zeros(graph.num_nodes(), dtype=torch.long)
        for etype in graph.canonical_etypes:
            src, dst, _ = graph.edges(form='all', etype=etype)
            # Count in-degrees for this edge type
            for i in range(len(dst)):
                degrees[dst[i]] += 1
            # Count out-degrees for this edge type
            for i in range(len(src)):
                degrees[src[i]] += 1
    
    avg_degree = torch.mean(degrees.float())
    print(f"\nDegree statistics:")
    print(f"  Average degree: {avg_degree:.2f}")
    print(f"  Max degree: {torch.max(degrees)}")
    print(f"  Min degree: {torch.min(degrees)}")
    
    # Calculate homophily for different degree ranges
    print(f"\nHomophily by degree ranges:")
    degree_ranges = [(0, 5), (6, 10), (11, 20), (21, 50), (51, float('inf'))]
    
    for min_deg, max_deg in degree_ranges:
        if max_deg == float('inf'):
            mask = degrees >= min_deg
            range_name = f"{min_deg}+"
        else:
            mask = (degrees >= min_deg) & (degrees < max_deg)
            range_name = f"{min_deg}-{max_deg-1}"
        
        if mask.sum() > 0:
            nodes_in_range = torch.where(mask)[0]
            homophily_values = [node_homophily_dict[node.item()] for node in nodes_in_range]
            avg_homophily_range = np.mean(homophily_values)
            print(f"  Degree {range_name}: {avg_homophily_range:.4f} ({len(nodes_in_range)} nodes)")
    
    # Summary
    print(f"\n=== SUMMARY ===")
    print(f"Dataset: FraudYelpDataset")
    print(f"Total nodes: {graph.num_nodes()}")
    print(f"Total edges: {graph.num_edges()}")
    print(f"Edge-based homophily: {edge_homophily:.4f}")
    print(f"Node-based homophily: {avg_node_homophily:.4f}")
    
    # Interpretation
    print(f"\n=== INTERPRETATION ===")
    if edge_homophily > 0.5:
        print(f"The graph shows homophily (edge homophily = {edge_homophily:.4f})")
        print(f"This means nodes tend to connect to other nodes with the same label.")
    else:
        print(f"The graph shows heterophily (edge homophily = {edge_homophily:.4f})")
        print(f"This means nodes tend to connect to other nodes with different labels.")
    
    return {
        'edge_homophily': edge_homophily,
        'node_homophily': avg_node_homophily,
        'class_homophily': dict(class_homophily),
        'num_nodes': graph.num_nodes(),
        'num_edges': graph.num_edges(),
        'label_distribution': {label_val.item(): count.item() for label_val, count in zip(unique_labels, counts)}
    }

if __name__ == "__main__":
    # Analyze homophily
    results = analyze_fraud_yelp_homophily() 