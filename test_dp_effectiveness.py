#!/usr/bin/env python3
"""
Test script to verify that DP noise is actually affecting MIA accuracy.
"""

import torch
import torch.nn.functional as F
import numpy as np
from graphslim.evaluation.utils import inference_via_confidence

def test_dp_effectiveness():
    """Test that DP noise actually affects MIA accuracy."""
    
    print("Testing DP Effectiveness on MIA Accuracy...")
    print("=" * 60)
    
    # Simulate model outputs (logits) for training and test sets
    n_train = 1000
    n_test = 1000
    n_classes = 7
    
    # Create realistic logits where training samples have higher confidence
    # This simulates the typical MIA scenario
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Training samples: higher confidence (more certain predictions)
    train_logits = torch.randn(n_train, n_classes) * 0.5 + 2.0
    # Test samples: lower confidence (less certain predictions)
    test_logits = torch.randn(n_test, n_classes) * 0.5 + 1.0
    
    # Create labels
    train_labels = torch.randint(0, n_classes, (n_train,))
    test_labels = torch.randint(0, n_classes, (n_test,))
    
    print(f"Training logits mean: {train_logits.mean():.4f}, std: {train_logits.std():.4f}")
    print(f"Test logits mean: {test_logits.mean():.4f}, std: {test_logits.std():.4f}")
    
    # Test different noise levels
    noise_levels = [0.0, 0.1, 0.2, 0.5, 1.0, 2.0]
    
    results = []
    
    for noise_std in noise_levels:
        print(f"\n--- Testing with noise_std={noise_std} ---")
        
        # Add noise to logits
        train_noisy = train_logits + torch.randn_like(train_logits) * noise_std
        test_noisy = test_logits + torch.randn_like(test_logits) * noise_std
        
        # Convert to probabilities
        train_probs = F.softmax(train_noisy, dim=1)
        test_probs = F.softmax(test_noisy, dim=1)
        
        # Calculate confidence scores
        train_conf = train_probs.max(dim=1)[0].numpy()
        test_conf = test_probs.max(dim=1)[0].numpy()
        
        print(f"Train confidence - mean: {train_conf.mean():.4f}, std: {train_conf.std():.4f}")
        print(f"Test confidence - mean: {test_conf.mean():.4f}, std: {test_conf.std():.4f}")
        
        # Calculate MIA accuracy using the same function as in the evaluation
        mia_acc = inference_via_confidence(
            train_probs.numpy(), 
            test_probs.numpy(), 
            train_labels.numpy(), 
            test_labels.numpy()
        )
        
        print(f"MIA Accuracy: {mia_acc:.4f}")
        results.append((noise_std, mia_acc))
        
        # Calculate entropy (higher entropy = more privacy)
        train_entropy = -(train_probs * torch.log(train_probs + 1e-8)).sum(dim=1).mean().item()
        test_entropy = -(test_probs * torch.log(test_probs + 1e-8)).sum(dim=1).mean().item()
        print(f"Average entropy - Train: {train_entropy:.4f}, Test: {test_entropy:.4f}")
    
    print("\n" + "=" * 60)
    print("SUMMARY:")
    print("=" * 60)
    for noise_std, mia_acc in results:
        print(f"Noise std: {noise_std:5.1f} | MIA Accuracy: {mia_acc:.4f}")
    
    # Check if DP is working
    baseline_mia = results[0][1]  # noise_std = 0.0
    print(f"\nBaseline MIA accuracy (no noise): {baseline_mia:.4f}")
    
    for noise_std, mia_acc in results[1:]:
        reduction = baseline_mia - mia_acc
        print(f"With noise_std={noise_std}: MIA accuracy = {mia_acc:.4f} (reduction: {reduction:.4f})")
    
    print("\n✅ DP effectiveness test completed!")

if __name__ == "__main__":
    test_dp_effectiveness() 