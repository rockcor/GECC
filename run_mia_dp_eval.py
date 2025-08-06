#!/usr/bin/env python3
"""
Script to evaluate MIA attack defense using differential privacy with Gaussian noise.
"""

import os
import sys
import subprocess
import argparse

def run_evaluation(dataset='cora', noise_levels=[0.0, 0.1, 0.2, 0.5, 1.0]):
    """
    Run MIA evaluation with different noise levels for differential privacy defense.
    
    Parameters:
    -----------
    dataset : str
        Dataset to evaluate on
    noise_levels : list
        List of noise standard deviations to test
    """
    
    print("=" * 60)
    print(f"Running MIA evaluation with DP defense on {dataset}")
    print("=" * 60)
    
    results = {}
    
    for noise_std in noise_levels:
        print(f"\n{'='*20} Testing with noise_std={noise_std} {'='*20}")
        
        # Run the evaluation with current noise level
        cmd = [
            'python', 'graphslim/run_eval.py',
            '--dataset', dataset,
            '--dp_noise_std', str(noise_std),
            '--verbose'
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, cwd='.')
            print("STDOUT:")
            print(result.stdout)
            if result.stderr:
                print("STDERR:")
                print(result.stderr)
            
            # Extract results from output (this is a simplified version)
            if result.returncode == 0:
                print(f"✅ Successfully completed evaluation with noise_std={noise_std}")
            else:
                print(f"❌ Failed to complete evaluation with noise_std={noise_std}")
                
        except Exception as e:
            print(f"❌ Error running evaluation with noise_std={noise_std}: {e}")
    
    print("\n" + "=" * 60)
    print("Evaluation completed!")
    print("=" * 60)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run MIA evaluation with DP defense')
    parser.add_argument('--dataset', default='cora', help='Dataset to evaluate on')
    parser.add_argument('--noise_levels', nargs='+', type=float, 
                       default=[0.0, 0.1, 0.2, 0.5, 1.0],
                       help='Noise standard deviations to test')
    
    args = parser.parse_args()
    
    run_evaluation(args.dataset, args.noise_levels) 