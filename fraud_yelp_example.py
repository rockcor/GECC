import torch
import dgl
from dgl.data import FraudDataset

# Load the FraudYelpDataset using DGL
dataset = FraudDataset('yelp', raw_dir='../../data')
graph = dataset[0]
num_classes = dataset.num_classes
feat = graph.ndata['feature']
label = graph.ndata['label']

# Print basic information about the dataset
print(f"Dataset loaded successfully!")
print(f"Number of nodes: {graph.num_nodes()}")
print(f"Number of edges: {graph.num_edges()}")
print(f"Number of classes: {num_classes}")
print(f"Feature dimension: {feat.shape[1]}")
print(f"Label distribution: {torch.bincount(label)}")

# Now you can use these variables for your graph neural network training:
# - graph: DGL graph object
# - num_classes: number of classes in the dataset
# - feat: node features tensor
# - label: node labels tensor 