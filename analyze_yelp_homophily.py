import os
import sys
import torch
import json
import numpy as np
import scipy.sparse as sp
from collections import defaultdict

# Add the parent directory to the path so we can import graphslim modules
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from graphslim.evaluation.utils import calculate_homophily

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

def load_yelp_temporal_data(data_path):
    """
    Load the Yelp temporal dataset.
    
    Parameters:
    -----------
    data_path : str
        Path to the Yelp data directory
        
    Returns:
    --------
    all_data : dict
        Dictionary containing data for each year
    metadata : dict
        Dataset metadata
    """
    # Load metadata
    metadata_path = os.path.join(data_path, "yelp_metadata.json")
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # Load temporal data
    temporal_path = os.path.join(data_path, "yelp_temporal.pt")
    all_data = torch.load(temporal_path, map_location='cpu')
    
    return all_data, metadata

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

def analyze_yelp_homophily(data_path):
    """
    Analyze homophily for the Yelp dataset across all years.
    
    Parameters:
    -----------
    data_path : str
        Path to the Yelp data directory
    """
    print("Loading Yelp temporal dataset...")
    all_data, metadata = load_yelp_temporal_data(data_path)
    
    print(f"Dataset has {metadata['num_classes']} classes and {metadata['num_features']} features")
    print(f"Years available: {metadata['years']}")
    
    # Analyze homophily for each year
    results = {}
    
    for year in metadata['years']:
        if year in all_data:
            data = all_data[year]
            print(f"\n=== Analyzing Year {year} ===")
            print(f"Nodes: {data.num_nodes}")
            print(f"Edges: {data.edge_index.size(1)//2}")
            print(f"Classes present: {torch.unique(data.y).tolist()}")
            
            # Convert edge_index to adjacency matrix for the existing function
            adj_matrix = edge_index_to_adj_matrix(data.edge_index, data.num_nodes)
            
            # Calculate edge-based homophily (using existing function)
            edge_homophily = calculate_homophily(data.y, adj_matrix)
            print(f"Edge-based homophily: {edge_homophily:.4f}")
            
            # Calculate node-based homophily
            node_homophily_dict, avg_node_homophily = calculate_node_homophily(data.edge_index, data.y)
            print(f"Average node homophily: {avg_node_homophily:.4f}")
            
            # Calculate homophily by class
            class_homophily = defaultdict(list)
            for node, homophily in node_homophily_dict.items():
                class_homophily[data.y[node].item()].append(homophily)
            
            print("Homophily by class:")
            for class_idx in sorted(class_homophily.keys()):
                class_name = metadata['idx_to_class'][str(class_idx)]
                avg_class_homophily = np.mean(class_homophily[class_idx])
                print(f"  {class_name} (class {class_idx}): {avg_class_homophily:.4f} ({len(class_homophily[class_idx])} nodes)")
            
            results[year] = {
                'edge_homophily': edge_homophily,
                'avg_node_homophily': avg_node_homophily,
                'class_homophily': dict(class_homophily),
                'num_nodes': data.num_nodes,
                'num_edges': data.edge_index.size(1)//2
            }
        else:
            print(f"Year {year} not found in data")
    
    # Summary statistics
    print("\n=== SUMMARY ===")
    print("Year\tEdge Homophily\tNode Homophily\tNodes\tEdges")
    print("-" * 60)
    for year in sorted(results.keys()):
        r = results[year]
        print(f"{year}\t{r['edge_homophily']:.4f}\t\t{r['avg_node_homophily']:.4f}\t\t{r['num_nodes']}\t{r['num_edges']}")
    
    # Overall average
    avg_edge_homophily = np.mean([r['edge_homophily'] for r in results.values()])
    avg_node_homophily = np.mean([r['avg_node_homophily'] for r in results.values()])
    print(f"\nOverall average edge homophily: {avg_edge_homophily:.4f}")
    print(f"Overall average node homophily: {avg_node_homophily:.4f}")
    
    return results

if __name__ == "__main__":
    # Path to Yelp data
    data_path = "graphslim/data/yelp"
    
    # Analyze homophily
    results = analyze_yelp_homophily(data_path) 