import os
import json
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
from tqdm import tqdm
from collections import defaultdict

def create_sample_yelp_dataset(output_dir, years=None):
    """
    Create a sample Yelp dataset with temporal information for testing.
    Based on the paper's description of Yelp dataset construction.
    
    Parameters:
    -----------
    output_dir : str
        Directory to save the processed dataset
    years : list, optional
        List of years to process (default is 2016-2021)
    """
    if years is None:
        years = list(range(2016, 2022))  # 2016-2021
    
    # Create output directories
    os.makedirs(output_dir, exist_ok=True)
    split_dir = '../../checkpoints/evolve_dataset/yelp'
    os.makedirs(split_dir, exist_ok=True)
    
    print("Creating sample Yelp dataset...")
    
    # Define incremental specifications for each task
    task_specs = {
        1: {'new_nodes': 1623, 'new_edges': 7682, 'new_classes': 2},
        2: {'new_nodes': 1881, 'new_edges': 14624, 'new_classes': 2},  # 3504-1623, 22306-7682
        3: {'new_nodes': 2987, 'new_edges': 43356, 'new_classes': 2},  # 6491-3504, 65662-22306
        4: {'new_nodes': 2244, 'new_edges': 43636, 'new_classes': 2},  # 8735-6491, 109298-65662
        5: {'new_nodes': 1524, 'new_edges': 23850, 'new_classes': 2},  # 10259-8735, 133148-109298
        6: {'new_nodes': 2594, 'new_edges': 46464, 'new_classes': 2}   # 12853-10259, 179612-133148
    }
    
    # Define all possible business categories
    all_categories = [
        "Restaurants", "Shopping", "Home Services", "Beauty & Spas", 
        "Health & Medical", "Local Services", "Auto Services", "Nightlife",
        "Professional Services", "Real Estate", "Hotels & Travel", "Active Life"
    ]
    
    # For each year, select the 2 largest categories
    year_categories = {}
    for year in years:
        # Randomly select 2 categories for each year
        year_categories[year] = random.sample(all_categories, 2)
    
    class_to_idx = {cat: i for i, cat in enumerate(all_categories)}
    
    # Create businesses for each task
    business_data = []
    business_ids = []
    cumulative_categories = set()  # Track all categories seen so far
    total_nodes = 0
    total_edges = 0
    
    # Generate business IDs for all tasks
    for task in range(1, 7):
        year = years[task-1]
        specs = task_specs[task]
        
        # Calculate new nodes and edges for this task
        new_nodes = specs['new_nodes']
        new_edges = specs['new_edges']
        total_nodes += new_nodes
        
        # Create new business IDs for this task
        new_business_ids = [f"business_{i}" for i in range(total_nodes - new_nodes, total_nodes)]
        task_business_ids = business_ids + new_business_ids
        business_ids = task_business_ids
        
        # Assign categories to new businesses
        for i, business_id in enumerate(new_business_ids):
            # For new businesses, assign categories from current year and previous years
            available_categories = list(cumulative_categories.union(set(year_categories[year])))
            if not available_categories:
                available_categories = year_categories[year]
            
            # Ensure new businesses cover all previous categories
            if i < len(available_categories):
                category = available_categories[i % len(available_categories)]
            else:
                category = random.choice(available_categories)
            
            business_data.append({
                "business_id": business_id,
                "name": f"Business {i + total_nodes - new_nodes}",
                "category": category,
                "city": random.choice(["San Francisco", "New York", "Los Angeles", "Chicago", "Las Vegas", "Phoenix"]),
                "state": random.choice(["CA", "NY", "IL", "NV", "AZ"]),
                "stars": round(random.uniform(1.0, 5.0), 1),
                "review_count": random.randint(0, 1000),
                "is_open": random.random() > 0.1,  # 90% chance of being open
                "year": year
            })
        
        # Update cumulative categories
        cumulative_categories.update(year_categories[year])
        
        print(f"Task {task} (Year {year}):")
        print(f"  New nodes: {new_nodes}")
        print(f"  New edges: {new_edges}")
        print(f"  New classes: {specs['new_classes']}")
        print(f"  Total nodes: {total_nodes}")
        print(f"  Total edges: {total_edges + new_edges}")
        total_edges += new_edges
    
    # Generate node features (300-dim GloVe embeddings)
    # For simplicity, we'll create random embeddings that simulate GloVe vectors
    node_features = {}
    for business in business_data:
        # Create random 300-dim vector to simulate GloVe embedding
        # In reality, this would be the average of all review embeddings
        features = np.random.normal(0, 1, 300).astype(np.float32)
        node_features[business["business_id"]] = features
    
    # Create reviews with timestamps
    reviews_by_year = {year: [] for year in years}
    user_ids = [f"user_{i}" for i in range(5000)]  # Increased number of users
    
    # Create edges based on temporal information
    edges_by_year = {year: set() for year in years}
    user_reviews = defaultdict(list)
    
    for year_idx, year in enumerate(years, 1):
        if year_idx > 6:  # Only process first 6 tasks
            break
            
        print(f"Preparing data for year {year} (task {year_idx})...")
        
        # Get incremental specifications for this task
        specs = task_specs[year_idx]
        new_edges = specs['new_edges']
        
        # Get businesses for this task
        task_business_ids = business_ids[:total_nodes]
        
        # Generate reviews for this year
        num_reviews = new_edges * 2  # Each edge needs at least 2 reviews
        for _ in range(num_reviews):
            business_id = random.choice(task_business_ids)
            user_id = random.choice(user_ids)
            
            # Generate a random date within the year
            start_date = datetime(year, 1, 1)
            end_date = datetime(year, 12, 31)
            random_days = random.randint(0, (end_date - start_date).days)
            review_date = start_date + timedelta(days=random_days)
            
            # Generate review text (in reality, this would be real review text)
            business = next(b for b in business_data if b["business_id"] == business_id)
            review_text = f"Review for {business['name']} in {business['city']}"
            
            review = {
                "review_id": f"review_{year}_{_}",
                "user_id": user_id,
                "business_id": business_id,
                "stars": business["stars"],
                "date": review_date.strftime("%Y-%m-%d"),
                "text": review_text
            }
            
            reviews_by_year[year].append(review)
            user_reviews[user_id].append((business_id, review_date, year))
    
    # Create edges between businesses reviewed by the same user within a month
    for user_id, reviews in user_reviews.items():
        # Sort reviews by date
        reviews.sort(key=lambda x: x[1])
        
        # Check each pair of reviews
        for i in range(len(reviews)):
            business_i, date_i, year_i = reviews[i]
            
            for j in range(i + 1, len(reviews)):
                business_j, date_j, year_j = reviews[j]
                
                # Skip if they're the same business
                if business_i == business_j:
                    continue
                
                # Check if the reviews are within a month (30 days)
                time_diff = abs((date_j - date_i).days)
                if time_diff <= 30:
                    # Add edge to the year of the later review
                    year = max(year_i, year_j)
                    edges_by_year[year].add((business_i, business_j))
    
    # Prepare data for each year
    all_data = {}
    cumulative_train_indices = set()
    cumulative_val_indices = set()
    cumulative_test_indices = set()
    
    # Create checkpoints directory for indices
    checkpoints_dir = '../checkpoints/yelp'
    os.makedirs(checkpoints_dir, exist_ok=True)
    
    for year_idx, year in enumerate(years, 1):
        if year_idx > 6:  # Only process first 6 tasks
            break
            
        print(f"Preparing data for year {year} (task {year_idx})...")
        
        # Get incremental specifications for this task
        specs = task_specs[year_idx]
        new_nodes = specs['new_nodes']
        
        # Get businesses for this task
        task_business_ids = business_ids[:total_nodes]
        
        # Create business ID to node index mapping
        business_to_idx = {business_id: i for i, business_id in enumerate(task_business_ids)}
        
        # Filter edges to only include valid businesses
        valid_edges = []
        for b1, b2 in edges_by_year[year]:
            if b1 in business_to_idx and b2 in business_to_idx:
                valid_edges.append((business_to_idx[b1], business_to_idx[b2]))
        
        # Create node features and labels
        x = torch.tensor([node_features[business_id] for business_id in task_business_ids], dtype=torch.float)
        y = torch.tensor([class_to_idx[business["category"]] for business in business_data[:total_nodes]], dtype=torch.long)
        
        # Create edge index
        edge_index = torch.tensor(valid_edges, dtype=torch.long).t().contiguous()
        # Make the graph undirected
        edge_index = to_undirected(edge_index, num_nodes=len(task_business_ids))
        
        # Create masks for training, validation, and testing (60/20/20 split)
        num_nodes = len(task_business_ids)
        indices = torch.randperm(num_nodes)
        train_size = int(num_nodes * 0.6)
        val_size = int(num_nodes * 0.2)
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]
        
        # Update cumulative indices
        cumulative_train_indices.update(train_indices.tolist())
        cumulative_val_indices.update(val_indices.tolist())
        cumulative_test_indices.update(test_indices.tolist())
        
        # Create masks
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        
        train_mask[list(cumulative_train_indices)] = True
        val_mask[list(cumulative_val_indices)] = True
        test_mask[list(cumulative_test_indices)] = True
        
        # Create PyG Data object
        data = Data(
            x=x,
            edge_index=edge_index,
            y=y,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            num_nodes=num_nodes
        )
        
        # Store data for this year
        all_data[year] = data
        
        # Save the split masks for this year
        split_year_dir = os.path.join(split_dir, f'split_{year_idx}')
        os.makedirs(split_year_dir, exist_ok=True)
        
        # Save masks for transductive setting
        torch.save(train_mask, os.path.join(split_year_dir, 'train_mask.pt'))
        torch.save(val_mask, os.path.join(split_year_dir, 'val_mask.pt'))
        torch.save(test_mask, os.path.join(split_year_dir, 'test_mask.pt'))
        
        # Save subgraph indices for inductive setting
        train_indices = torch.nonzero(train_mask, as_tuple=False).squeeze().tolist()
        if not isinstance(train_indices, list):
            train_indices = [train_indices]
        torch.save(train_indices, os.path.join(split_year_dir, 'subgraph.pt'))
        
        # Save indices to checkpoints directory
        year_checkpoint_dir = os.path.join(checkpoints_dir, f'task_{year_idx}')
        os.makedirs(year_checkpoint_dir, exist_ok=True)
        
        # Save node indices
        torch.save(torch.tensor(list(range(num_nodes))), os.path.join(year_checkpoint_dir, 'node_indices.pt'))
        
        # Save edge indices
        edge_indices = torch.tensor(valid_edges)
        torch.save(edge_indices, os.path.join(year_checkpoint_dir, 'edge_indices.pt'))
        
        # Save class indices
        class_indices = torch.unique(y)
        torch.save(class_indices, os.path.join(year_checkpoint_dir, 'class_indices.pt'))
        
        print(f"Year {year} (Task {year_idx}):")
        print(f"  New nodes: {new_nodes}")
        print(f"  New edges: {len(valid_edges)//2}")
        print(f"  New classes: {len(year_categories[year])}")
    
    # Save the full processed dataset
    print("Saving the processed dataset...")
    torch.save(all_data, os.path.join(output_dir, 'yelp_temporal.pt'))
    
    # Save metadata
    metadata = {
        'years': years[:6],  # Only include first 6 years
        'class_to_idx': class_to_idx,
        'idx_to_class': {i: cat for cat, i in class_to_idx.items()},
        'num_classes': len(all_categories),
        'num_features': 300,
        'year_categories': year_categories
    }
    
    with open(os.path.join(output_dir, 'yelp_metadata.json'), 'w') as f:
        json.dump(metadata, f)
    
    print("Sample Yelp dataset processing complete!")

if __name__ == "__main__":
    # Example usage
    output_dir = "../data/yelp"
    create_sample_yelp_dataset(output_dir) 