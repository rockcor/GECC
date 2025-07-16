import os
import sys
import torch
import json
import argparse
from torch_geometric.nn import GCNConv
import torch.nn.functional as F

# Add the parent directory to the path so we can import graphslim modules
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from graphslim.config import get_args
from graphslim.dataset.split_tool import get_split
from graphslim.utils import seed_everything

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x

def test_yelp_splits(args):
    """Test the Yelp temporal splits by loading one of them and training a simple GCN model."""
    print(f"Testing Yelp temporal splits for split_idx: {args.si}")
    
    # Load metadata
    metadata_path = os.path.join("../data/yelp", "yelp_metadata.json")
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    print(f"Dataset has {metadata['num_classes']} classes and {metadata['num_features']} features")
    
    # Load the split with the existing code
    graph = get_split(args, args.si)
    
    print(f"Loaded graph with {graph.num_nodes} nodes and {graph.edge_index.size(1)//2} edges")
    print(f"Training nodes: {graph.train_mask.sum().item()}")
    print(f"Validation nodes: {graph.val_mask.sum().item()}")
    print(f"Test nodes: {graph.test_mask.sum().item()}")
    
    # Create a simple GCN model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GCN(
        in_channels=metadata['num_features'],
        hidden_channels=64,
        out_channels=metadata['num_classes']
    ).to(device)
    
    # Move data to device
    x = graph.feat_full.to(device)
    edge_index = graph.edge_index.to(device)
    y = graph.labels_full.to(device)
    
    train_mask = graph.train_mask.to(device)
    val_mask = graph.val_mask.to(device)
    test_mask = graph.test_mask.to(device)
    
    # Train the model for a few epochs
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = torch.nn.CrossEntropyLoss()
    
    print("Training model for 10 epochs...")
    
    model.train()
    for epoch in range(10):
        optimizer.zero_grad()
        out = model(x, edge_index)
        loss = criterion(out[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            out = model(x, edge_index)
            # Training accuracy
            pred = out[train_mask].argmax(dim=1)
            train_acc = (pred == y[train_mask]).float().mean().item()
            
            # Validation accuracy
            pred = out[val_mask].argmax(dim=1)
            val_acc = (pred == y[val_mask]).float().mean().item()
        
        print(f"Epoch {epoch+1:02d}, Loss: {loss.item():.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
    
    # Test accuracy
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index)
        pred = out[test_mask].argmax(dim=1)
        test_acc = (pred == y[test_mask]).float().mean().item()
    
    print(f"Test Accuracy: {test_acc:.4f}")

if __name__ == "__main__":
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='yelp', help='Dataset name')
    parser.add_argument('--si', type=str, default='1', help='Split index to load')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--setting', type=str, default='trans', help='Setting type (trans or ind)')
    parser.add_argument('--split', type=str, default='fixed', help='Split type')
    args = parser.parse_args()
    
    # Set random seed
    seed_everything(args.seed)
    
    # Test the Yelp splits
    test_yelp_splits(args) 