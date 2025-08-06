import os
import sys

# Add the parent directory to sys.path to allow importing graphslim
if os.path.abspath('..') not in sys.path:
    sys.path.append(os.path.abspath('..'))

# Also add the current directory to sys.path
if os.path.abspath('.') not in sys.path:
    sys.path.append(os.path.abspath('.'))

from graphslim.config import cli
from graphslim.dataset import *
from graphslim.evaluation import Evaluator, PropertyEvaluator

if __name__ == '__main__':
    args = cli(standalone_mode=False)
    data = get_dataset(args.dataset, args, load_path=args.load_path)
    
    # Add DP noise parameter if not present
    if not hasattr(args, 'dp_noise_std'):
        args.dp_noise_std = 1.0  # Increased from 0.1 to 1.0 for more effective DP defense
        print(f"Warning: Using default dp_noise_std={args.dp_noise_std}. For better MIA defense, consider using 1.0-2.0")
    
    if args.eval_whole:
        # evaluator = PropertyEvaluator(args)
        evaluator = Evaluator(args)
        evaluator.evaluate(data, reduced=False, model_type='GCN')
        #evaluator.MIA_evaluate(data, reduced=False, model_type='GCN')
    else:
        if args.attack is not None:
            data = attack(data, args)
            args.save_path = f'checkpoints'
        
        evaluator = Evaluator(args)

        # Run MIA evaluation with DP defense
        print("=" * 50)
        print(f"Running MIA evaluation with DP defense (noise_std={args.dp_noise_std})...")
        evaluator.MIA_evaluate_with_dp(data, reduced=False, model_type='GCN', noise_std=args.dp_noise_std)
        
        print("=" * 50)
        print("Evaluation completed!")
