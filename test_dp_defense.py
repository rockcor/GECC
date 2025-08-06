#!/usr/bin/env python3
"""
Simple test script to verify differential privacy defense implementation.
"""

import torch
import torch.nn.functional as F
import numpy as np

def test_dp_defense():
    """Test the differential privacy defense by adding noise to logits."""
    
    print("Testing Differential Privacy Defense...")
    
    # Create sample logits
    batch_size = 100
    num_classes = 7
    logits = torch.randn(batch_size, num_classes)
    
    print(f"Original logits shape: {logits.shape}")
    print(f"Original logits mean: {logits.mean():.4f}, std: {logits.std():.4f}")
    
    # Test different noise levels
    noise_levels = [0.0, 0.1, 0.2, 0.5, 1.0]
    
    for noise_std in noise_levels:
        print(f"\n--- Testing with noise_std={noise_std} ---")
        
        # Add noise to logits
        noise = torch.randn_like(logits) * noise_std
        noisy_logits = logits + noise
        
        # Convert to probabilities
        probs = F.softmax(noisy_logits, dim=1)
        
        print(f"Noisy logits mean: {noisy_logits.mean():.4f}, std: {noisy_logits.std():.4f}")
        print(f"Probabilities mean: {probs.mean():.4f}, std: {probs.std():.4f}")
        
        # Test MIA-like scenario
        # Simulate training vs test confidence distributions
        train_conf = probs.max(dim=1)[0].mean().item()
        test_conf = probs.max(dim=1)[0].mean().item()
        
        print(f"Average confidence (train-like): {train_conf:.4f}")
        print(f"Average confidence (test-like): {test_conf:.4f}")
        
        # Calculate entropy (higher entropy = more privacy)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean().item()
        print(f"Average entropy: {entropy:.4f}")
    
    print("\n✅ Differential privacy defense test completed!")

def test_mia_simulation():
    """Simulate MIA attack with and without DP defense."""
    
    print("\n" + "="*50)
    print("Simulating MIA Attack with DP Defense")
    print("="*50)
    
    # Create synthetic data
    n_train = 500
    n_test = 500
    n_classes = 7
    
    # Simulate model outputs (logits)
    train_logits = torch.randn(n_train, n_classes)
    test_logits = torch.randn(n_test, n_classes)
    
    # Without DP defense
    train_probs_no_dp = F.softmax(train_logits, dim=1)
    test_probs_no_dp = F.softmax(test_logits, dim=1)
    
    # With DP defense
    noise_std = 0.2
    train_logits_dp = train_logits + torch.randn_like(train_logits) * noise_std
    test_logits_dp = test_logits + torch.randn_like(test_logits) * noise_std
    train_probs_dp = F.softmax(train_logits_dp, dim=1)
    test_probs_dp = F.softmax(test_logits_dp, dim=1)
    
    # Calculate confidence scores
    train_conf_no_dp = train_probs_no_dp.max(dim=1)[0].numpy()
    test_conf_no_dp = test_probs_no_dp.max(dim=1)[0].numpy()
    train_conf_dp = train_probs_dp.max(dim=1)[0].numpy()
    test_conf_dp = train_probs_dp.max(dim=1)[0].numpy()
    
    print(f"Without DP - Train conf mean: {train_conf_no_dp.mean():.4f}, std: {train_conf_no_dp.std():.4f}")
    print(f"Without DP - Test conf mean: {test_conf_no_dp.mean():.4f}, std: {test_conf_no_dp.std():.4f}")
    print(f"With DP - Train conf mean: {train_conf_dp.mean():.4f}, std: {train_conf_dp.std():.4f}")
    print(f"With DP - Test conf mean: {test_conf_dp.mean():.4f}, std: {test_conf_dp.std():.4f}")
    
    # Simple MIA accuracy simulation
    # Higher confidence difference = easier MIA attack
    conf_diff_no_dp = abs(train_conf_no_dp.mean() - test_conf_no_dp.mean())
    conf_diff_dp = abs(train_conf_dp.mean() - test_conf_dp.mean())
    
    print(f"\nConfidence difference (no DP): {conf_diff_no_dp:.4f}")
    print(f"Confidence difference (with DP): {conf_diff_dp:.4f}")
    print(f"DP reduces confidence difference by: {((conf_diff_no_dp - conf_diff_dp) / conf_diff_no_dp * 100):.1f}%")
    
    print("\n✅ MIA simulation completed!")

if __name__ == '__main__':
    test_dp_defense()
    test_mia_simulation() 