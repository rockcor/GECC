import torch
import dgl
from dgl.data import FraudDataset

def load_fraud_yelp_dataset():
    """
    Load the FraudYelpDataset using DGL and extract the required components.
    
    Returns:
        tuple: (graph, num_classes, features, labels)
    """
    # Load the FraudYelpDataset using DGL
    dataset = FraudDataset('yelp', raw_dir='./data')
    
    # Get the first (and only) graph from the dataset
    graph = dataset[0]
    
    # Get the number of classes
    num_classes = dataset.num_classes
    
    # Extract node features and labels
    feat = graph.ndata['feature']
    label = graph.ndata['label']
    
    print(f"Dataset loaded successfully!")
    print(f"Number of nodes: {graph.num_nodes()}")
    print(f"Number of edges: {graph.num_edges()}")
    print(f"Number of classes: {num_classes}")
    print(f"Feature dimension: {feat.shape[1]}")
    print(f"Label distribution: {torch.bincount(label)}")
    
    return graph, num_classes, feat, label

if __name__ == "__main__":
    # Load the dataset
    graph, num_classes, feat, label = load_fraud_yelp_dataset()
    
    # Example usage of the extracted components
    print("\nExample usage:")
    print(f"dataset = FraudDataset('yelp', raw_dir='../../data')")
    print(f"graph = dataset[0]")
    print(f"num_classes = dataset.num_classes")
    print(f"feat = graph.ndata['feature']")
    print(f"label = graph.ndata['label']")
    
    # You can now use these variables for your graph neural network training
    print(f"\nVariables available:")
    print(f"- graph: DGL graph object with {graph.num_nodes()} nodes and {graph.num_edges()} edges")
    print(f"- num_classes: {num_classes}")
    print(f"- feat: Node features tensor of shape {feat.shape}")
    print(f"- label: Node labels tensor of shape {label.shape}") 