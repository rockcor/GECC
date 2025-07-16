import os
import time
import torch
import sys
import resource
import warnings
import numpy as np

warnings.simplefilter(action='ignore', category=FutureWarning)

if os.path.abspath("..") not in sys.path:
    sys.path.append(os.path.abspath(".."))

from graphslim.config import get_args
from graphslim.dataset.split_tool import get_split
from graphslim.evaluation import *
from graphslim.condensation import *
from graphslim.sparsification import *
from graphslim.coarsening import *
from graphslim.utils import to_camel_case, seed_everything
from graphslim.dataset.loader import (
    find_clusters_for_flipped_nodes, 
    summarize_flipped_nodes_clusters, 
    print_flipped_nodes_cluster_mapping,
    analyze_all_synthetic_nodes,
    print_synthetic_node_analysis,
    remove_corrupted_synthetic_nodes_with_analysis,
    analyze_assignment_matrix,
    enforce_two_connections_per_synthetic,
    remove_duplicate_synthetic_nodes
)

if __name__ == "__main__":
    args = get_args()
    start_time = time.time()
    #  torch.cuda.reset_peak_memory_stats()
    #  start_cpu = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    seed_everything(args.seed)
    graph = get_split(args, args.si)
    print(f"[Time] get_data: {time.time() - start_time:.2f} s")
    start_time = time.time()

    # Print class distribution
    labels_before = graph.labels_train.clone()
    class_counts_before = {}
    for c in range(graph.nclass):
        class_counts_before[c] = (graph.labels_train == c).sum().item()
    print(f"Class distribution: {class_counts_before}")

    # Store info about class 1 nodes (fixed: was using class 0 incorrectly)
    class_1_indices = torch.where(graph.labels_train == 1)[0]
    print(f"Class 1 has {len(class_1_indices)} nodes before adding noise")
    
    # Add noise to class 1 node features
    noise_level = 0.5  # Default noise level
    if hasattr(args, 'noise_level'):
        noise_level = args.noise_level
    
    print(f"Adding noise with level {noise_level} to class 1 node features")
    
    # Get original feature statistics for class 1
    orig_features = graph.feat_train[class_1_indices]
    feat_mean = orig_features.mean(dim=0, keepdim=True)
    feat_std = orig_features.std(dim=0, keepdim=True) + 1e-6  # Avoid division by zero
    
    # Generate noise
    noise = torch.randn_like(orig_features) * feat_std * noise_level
    
    # Apply noise to class 1 features
    graph.feat_train[class_1_indices] = orig_features + noise
    
    # Store the indices of noisy nodes for later reference
    graph.noisy_indices = class_1_indices
    
    # Print statistics about the added noise
    relative_noise = noise.abs().mean() / orig_features.abs().mean()
    print(f"Added noise with relative magnitude: {relative_noise.item():.4f}")
    
    # Calculate feature distance before and after adding noise
    l2_dist = torch.norm(orig_features - graph.feat_train[class_1_indices], dim=1).mean()
    print(f"Average L2 distance after adding noise: {l2_dist.item():.4f}")

    # if args.attack is not None:
    if args.method == "kcenter" and not args.agg:
        agent = KCenter(
            setting=args.setting,
            reduction_rate=args.reduction_rate,
            data=graph,
            args=args,
        )
    elif args.method == "kcenter" and args.agg:
        agent = KCenterAgg(setting=args.setting, data=graph, args=args)
    elif args.method == "herding" and not args.agg:
        agent = Herding(setting=args.setting, data=graph, args=args)
    elif args.method == "herding" and args.agg:
        agent = HerdingAgg(setting=args.setting, data=graph, args=args)
    elif args.method == "random":
        agent = Random(setting=args.setting, data=graph, args=args)
    elif args.method == "cent_p":
        agent = CentP(setting=args.setting, data=graph, args=args)
    elif args.method == "cent_d":
        agent = CentD(setting=args.setting, data=graph, args=args)
    elif args.method == "simgc":
        agent = SimGC(setting=args.setting, data=graph, args=args)
    elif args.method == "gcond":
        agent = GCond(setting=args.setting, data=graph, args=args)
    elif args.method == "doscond":
        agent = DosCond(setting=args.setting, data=graph, args=args)
    elif args.method in ["doscondx"]:
        agent = DosCondX(setting=args.setting, data=graph, args=args)
    elif args.method in ["gcondx"]:
        agent = GCondX(setting=args.setting, data=graph, args=args)
    elif args.method == "sfgc":
        agent = SFGC(setting=args.setting, data=graph, args=args)
    elif args.method == "sgdd":
        agent = SGDD(setting=args.setting, data=graph, args=args)
    elif args.method == "gcsntk":
        agent = GCSNTK(setting=args.setting, data=graph, args=args)
    elif args.method == "msgc":
        agent = MSGC(setting=args.setting, data=graph, args=args)
    elif args.method == "geom":
        agent = GEOM(setting=args.setting, data=graph, args=args)
    elif args.method == "vng":
        agent = VNG(setting=args.setting, data=graph, args=args)
    elif args.method == "clustering" and not args.agg:
        agent = Cluster(setting=args.setting, data=graph, args=args)
    elif args.method == "clustering" and args.agg:
        agent = ClusterAgg(setting=args.setting, data=graph, args=args)
    elif args.method == "gecc":
        agent = GECC(setting=args.setting, data=graph, args=args)
    elif args.method == "averaging":
        agent = Average(setting=args.setting, data=graph, args=args)
    elif args.method == "gcdm":
        agent = GCDM(setting=args.setting, data=graph, args=args)
    elif args.method == "gcdmx":
        agent = GCDMX(setting=args.setting, data=graph, args=args)
    elif args.method == "gdem":
        agent = GDEM(setting=args.setting, data=graph, args=args)
    else:
        agent = eval(to_camel_case(args.method))(
            setting=args.setting, data=graph, args=args
        )
    reduced_graph = agent.reduce(graph, verbose=args.verbose)
    print(f"[Time] reduce: {time.time() - start_time:.2f} s")
    start_time = time.time()

    # Remove duplicate synthetic nodes
    if hasattr(reduced_graph, 'assignment'):
        print("\n=== REMOVING DUPLICATE SYNTHETIC NODES ===")
        reduced_graph = remove_duplicate_synthetic_nodes(reduced_graph)

    # Analyze the assignment matrix structure
    if hasattr(reduced_graph, 'assignment'):
        print("\n=== ANALYZING ASSIGNMENT MATRIX STRUCTURE ===")
        matrix_stats = analyze_assignment_matrix(reduced_graph, print_details=True)
        
        # Check if we need to enforce exactly two connections per synthetic node
        if hasattr(args, 'enforce_two_connections') and args.enforce_two_connections:
            print("\n=== ENFORCING TWO CONNECTIONS PER SYNTHETIC NODE ===")
            reduced_graph = enforce_two_connections_per_synthetic(reduced_graph)
            
            # Re-analyze after modification
            print("\n=== ANALYZING ASSIGNMENT MATRIX AFTER MODIFICATION ===")
            matrix_stats_after = analyze_assignment_matrix(reduced_graph, print_details=True)
            
            # Check for duplicates that might have been introduced
            print("\n=== CHECKING FOR DUPLICATES AFTER ENFORCING TWO CONNECTIONS ===")
            reduced_graph = remove_duplicate_synthetic_nodes(reduced_graph)
        
        # Save the matrix statistics if requested
        if hasattr(args, 'save_analysis') and args.save_analysis:
            import pickle
            with open(f"{args.save_path}/assignment_matrix_stats_{args.dataset}_{args.si}.pkl", 'wb') as f:
                pickle.dump(matrix_stats, f)
            print(f"Saved assignment matrix statistics to {args.save_path}/assignment_matrix_stats_{args.dataset}_{args.si}.pkl")

    # Analyze synthetic nodes with respect to noisy nodes
    if hasattr(graph, 'noisy_indices') and hasattr(reduced_graph, 'assignment'):
        print("\n=== ANALYZING SYNTHETIC NODES WITH RESPECT TO NOISY NODES ===")
        
        # Copy noisy_indices from graph to reduced_graph for analysis
        reduced_graph.flipped_indices = graph.noisy_indices
        
        # Analyze all synthetic nodes and print detailed information
        analysis = analyze_all_synthetic_nodes(reduced_graph)
        
        # Count synthetic nodes of class 1
        class_1_syn_indices = torch.where(reduced_graph.labels_syn == 1)[0]
        print(f"There are {len(class_1_syn_indices)} synthetic nodes of class 1")
        
        # Analyze how noisy nodes are distributed across synthetic nodes
        print_synthetic_node_analysis(analysis, detailed=True, limit=None)  # No limit - show all nodes
        
        # Save the analysis to a file if requested
        if hasattr(args, 'save_analysis') and args.save_analysis:
            import pickle
            with open(f"{args.save_path}/synthetic_node_analysis_{args.dataset}_{args.si}.pkl", 'wb') as f:
                pickle.dump(analysis, f)
            print(f"Saved analysis to {args.save_path}/synthetic_node_analysis_{args.dataset}_{args.si}.pkl")
            
        # Remove synthetic nodes connected to corrupted nodes above threshold
        corruption_threshold = 0.5  # Default threshold
        if hasattr(args, 'corruption_threshold'):
            corruption_threshold = args.corruption_threshold
            
        print(f"\n=== REMOVING SYNTHETIC NODES WITH CORRUPTION RATIO >= {corruption_threshold} ===")
        
        # Find synthetic nodes exceeding the corruption threshold
        synthetic_to_remove = []
        for node_id, info in analysis.items():
            if info['corruption_ratio'] >= corruption_threshold:
                synthetic_to_remove.append(node_id)
        
        if synthetic_to_remove:
            # Create a mask for nodes to keep
            keep_indices = [i for i in range(reduced_graph.feat_syn.shape[0]) 
                          if i not in synthetic_to_remove]
            
            # Store stats before removal
            num_before = reduced_graph.feat_syn.shape[0]
            
            # Update all relevant attributes in the reduced graph
            if len(keep_indices) > 0:  # Make sure we're not removing all nodes
                reduced_graph.feat_syn = reduced_graph.feat_syn[keep_indices]
                reduced_graph.labels_syn = reduced_graph.labels_syn[keep_indices]
                reduced_graph.adj_syn = reduced_graph.adj_syn[keep_indices][:, keep_indices]
                if hasattr(reduced_graph, 'assignment'):
                    reduced_graph.assignment = reduced_graph.assignment[keep_indices]
                
                # Report stats after removal
                num_after = reduced_graph.feat_syn.shape[0]
                print(f"Removed {num_before - num_after} synthetic nodes out of {num_before} ({(num_before - num_after)/num_before*100:.2f}%)")
                
                # List the node IDs that were removed
                print(f"Removed synthetic nodes: {sorted(synthetic_to_remove)}")
                
                # Count how many class 1 synthetic nodes were removed
                removed_class1 = sum(1 for i in synthetic_to_remove if i in class_1_syn_indices.cpu().tolist())
                print(f"Removed {removed_class1} synthetic nodes of class 1 (out of {len(class_1_syn_indices)})")
            else:
                print("WARNING: Cannot remove all synthetic nodes. Keeping the original graph.")
        else:
            print("No synthetic nodes meet the corruption threshold for removal.")
    else:
        print("\nCan't analyze synthetic nodes - missing necessary attributes")

    if args.method in [
        "variation_edges",
        "variation_neighborhoods",
        "vng",
        "heavy_edge",
        "algebraic_JC",
        "affinity_GS",
        "kron",
    ]:
        if args.setting == "trans":
            print(
                "real reduction rate",
                reduced_graph.feat_syn.shape[0] / graph.x.shape[0] * 100,
                "%",
            )
        else:
            print(
                "real reduction rate",
                reduced_graph.feat_syn.shape[0] / sum(graph.train_mask).item() * 100,
                "%",
            )
    evaluator = Evaluator(args)
    res_mean, res_std = evaluator.evaluate(
        reduced_graph, model_type=args.final_eval_model
    )
    evaluator = Evaluator(args)
    res_mean, res_std = evaluator.evaluate(graph, reduced=False, model_type='GCN')
    print(f"[Time] evaluation: {time.time() - start_time:.2f} s")
