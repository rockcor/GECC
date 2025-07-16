import os
import torch
import numpy as np
import torch_geometric
from tqdm import tqdm
import pandas as pd
from collections import defaultdict
import json
import pickle
import os.path as osp
from torch_geometric.data import Data
from sklearn.feature_extraction.text import CountVectorizer
from torch_geometric.utils import to_undirected
import nltk
from nltk.tokenize import word_tokenize
import gensim.downloader
from scipy.sparse import csr_matrix
import torch.nn.functional as F

# Download necessary NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

def load_glove_vectors():
    """Load pre-trained GloVe word embeddings"""
    print("Loading GloVe word embeddings...")
    try:
        return gensim.downloader.load('glove-wiki-gigaword-300')
    except Exception as e:
        print(f"Error loading GloVe embeddings: {e}")
        print("Please make sure gensim is installed: pip install gensim")
        raise

def preprocess_yelp_dataset(data_dir, output_dir, years=None):
    """
    Preprocess the Yelp dataset with temporal information.
    
    Parameters:
    -----------
    data_dir : str
        Directory containing the Yelp dataset files
    output_dir : str
        Directory to save the processed dataset
    years : list, optional
        List of years to process (default is 2016-2021)
    """
    if years is None:
        years = list(range(2016, 2022))  # 2016-2021
    
    # Create output directories if they don't exist
    os.makedirs(output_dir, exist_ok=True)
    split_dir = '../checkpoints/evolve_dataset/yelp'
    os.makedirs(split_dir, exist_ok=True)
    
    # Load Yelp data
    print("Loading Yelp dataset...")
    
    # Paths for Yelp dataset files
    business_path = os.path.join(data_dir, 'yelp_dataset', 'yelp_academic_dataset_business.json')
    review_path = os.path.join(data_dir, 'yelp_dataset', 'yelp_academic_dataset_review.json')
    
    # Check if files exist
    if not os.path.exists(business_path) or not os.path.exists(review_path):
        raise FileNotFoundError(f"Yelp dataset files not found in {data_dir}/yelp_dataset/. Please download the Yelp dataset from https://www.yelp.com/dataset")
    
    # Load business data
    print("Loading business data...")
    businesses = []
    with open(business_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f):
            businesses.append(json.loads(line))
    
    businesses_df = pd.DataFrame(businesses)
    
    # Extract categories and create a mapping of business_id to categories
    print("Processing business categories...")
    business_categories = {}
    category_counts = defaultdict(int)
    
    for _, row in tqdm(businesses_df.iterrows(), total=len(businesses_df)):
        if pd.isna(row['categories']):
            continue
        
        # Extract categories and clean them
        categories = [cat.strip() for cat in row['categories'].split(',')]
        business_categories[row['business_id']] = categories
        
        # Count category occurrences
        for category in categories:
            category_counts[category] += 1
    
    # Find the top categories
    top_categories = sorted(category_counts.items(), key=lambda x: x[1], reverse=True)
    
    # We'll create a dataset where each business is a node,
    # and the node label is the top category it belongs to
    
    # Select the top categories as classes (2 categories per year for 6 years = 12 categories)
    top_class_categories = [cat for cat, _ in top_categories[:12]]
    class_to_idx = {cat: i for i, cat in enumerate(top_class_categories)}
    
    # Load GloVe embeddings for text features
    glove_model = load_glove_vectors()
    
    # Load review data
    print("Loading review data...")
    
    # We'll process the reviews in chunks to avoid memory issues
    chunk_size = 100000
    reviews_by_year = {year: [] for year in years}
    business_reviews = defaultdict(list)
    review_count = 0
    
    # Process reviews in chunks
    with open(review_path, 'r', encoding='utf-8') as f:
        reviews_chunk = []
        
        for i, line in tqdm(enumerate(f)):
            review = json.loads(line)
            review_date = pd.to_datetime(review['date'])
            review_year = review_date.year
            
            # Only keep reviews from our target years
            if review_year in years:
                reviews_chunk.append(review)
                reviews_by_year[review_year].append(review)
                business_reviews[review['business_id']].append(review['text'])
                review_count += 1
            
            # Process chunk when it reaches the chunk size
            if len(reviews_chunk) >= chunk_size:
                reviews_chunk = []
                
    print(f"Processed {review_count} reviews from years {years}")
    
    # Create a mapping of which businesses appear in which years
    business_years = defaultdict(set)
    for year in years:
        for review in reviews_by_year[year]:
            business_years[review['business_id']].add(year)
    
    # Create node features by averaging word embeddings of all reviews for each business
    print("Creating node features...")
    node_features = {}
    for business_id, reviews in tqdm(business_reviews.items()):
        if not reviews:
            continue
        
        # Concatenate all reviews
        all_text = " ".join(reviews)
        
        # Tokenize
        tokens = word_tokenize(all_text.lower())
        
        # Get embeddings for each token
        token_vectors = []
        for token in tokens:
            if token in glove_model:
                token_vectors.append(glove_model[token])
        
        # Skip if no tokens have embeddings
        if not token_vectors:
            continue
        
        # Average the vectors
        node_features[business_id] = np.mean(token_vectors, axis=0)
    
    # Create edges based on temporal information
    # An edge is formed if a user reviews two businesses within a month
    print("Creating temporal edges...")
    edges_by_year = {year: set() for year in years}
    user_reviews = defaultdict(list)
    
    # First, organize reviews by user
    for year in years:
        for review in reviews_by_year[year]:
            user_id = review['user_id']
            business_id = review['business_id']
            date = pd.to_datetime(review['date'])
            user_reviews[user_id].append((business_id, date, year))
    
    # Then, create edges between businesses reviewed by the same user within a month
    for user_id, reviews in tqdm(user_reviews.items()):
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
    cumulative_nodes = set()
    for year_idx, year in enumerate(years, 1):
        print(f"Preparing data for year {year} (task {year_idx})...")
        
        # Get businesses that have reviews in this year
        businesses_in_year = {review['business_id'] for review in reviews_by_year[year]}
        
        # Add all businesses from previous years
        businesses_in_year.update(cumulative_nodes)
        cumulative_nodes.update(businesses_in_year)
        
        # Filter businesses that have node features and belong to one of our top categories
        valid_businesses = []
        for business_id in businesses_in_year:
            if business_id not in node_features:
                continue
            
            if business_id not in business_categories:
                continue
            
            # Check if the business belongs to at least one of our top categories
            business_cats = business_categories[business_id]
            top_cat = None
            for cat in business_cats:
                if cat in class_to_idx:
                    top_cat = cat
                    break
            
            if top_cat is not None:
                valid_businesses.append((business_id, top_cat))
        
        # Create a mapping of business ID to node index
        business_to_idx = {business_id: i for i, (business_id, _) in enumerate(valid_businesses)}
        
        # Filter edges to only include valid businesses
        valid_edges = []
        for b1, b2 in edges_by_year[year]:
            if b1 in business_to_idx and b2 in business_to_idx:
                valid_edges.append((business_to_idx[b1], business_to_idx[b2]))
        
        # Create node features and labels
        x = torch.tensor([node_features[business_id] for business_id, _ in valid_businesses], dtype=torch.float)
        y = torch.tensor([class_to_idx[cat] for _, cat in valid_businesses], dtype=torch.long)
        
        # Create edge index
        if valid_edges:
            edge_index = torch.tensor(valid_edges, dtype=torch.long).t().contiguous()
            # Make the graph undirected
            edge_index = to_undirected(edge_index, num_nodes=len(valid_businesses))
        else:
            # Create an empty edge index if no edges
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        
        # Create masks for training, validation, and testing (60/20/20 split)
        num_nodes = len(valid_businesses)
        indices = torch.randperm(num_nodes)
        train_size = int(num_nodes * 0.6)
        val_size = int(num_nodes * 0.2)
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]
        
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        
        train_mask[train_indices] = True
        val_mask[val_indices] = True
        test_mask[test_indices] = True
        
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
        torch.save(train_mask, os.path.join(split_year_dir, 'train_mask.pt'))
        torch.save(val_mask, os.path.join(split_year_dir, 'val_mask.pt'))
        torch.save(test_mask, os.path.join(split_year_dir, 'test_mask.pt'))
        
        print(f"Year {year} (Task {year_idx}): {num_nodes} nodes, {edge_index.size(1)//2} edges")
    
    # Save the full processed dataset
    print("Saving the processed dataset...")
    torch.save(all_data, os.path.join(output_dir, 'yelp_temporal.pt'))
    
    # Save metadata
    metadata = {
        'years': years,
        'class_to_idx': class_to_idx,
        'idx_to_class': {i: cat for cat, i in class_to_idx.items()},
        'num_classes': len(class_to_idx),
        'num_features': 300  # GloVe dimension
    }
    
    with open(os.path.join(output_dir, 'yelp_metadata.json'), 'w') as f:
        json.dump(metadata, f)
    
    print("Yelp dataset processing complete!")

if __name__ == "__main__":
    # Example usage
    data_dir = "../../data"
    output_dir = "../../data/yelp"
    preprocess_yelp_dataset(data_dir, output_dir) 