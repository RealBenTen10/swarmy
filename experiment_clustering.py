"""
Experiment script for testing object clustering with anti-agents.
Runs multiple simulations with different percentages of anti-agents.
"""
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from swarmy.experiment import Experiment
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from controller.normal_clustering_controller import NormalClusteringController
from controller.anti_clustering_controller import AntiClusteringController
from world.clustering_world import ClusteringWorld
from agent.clustering_agent import ClusteringAgent
from utils.cluster_metrics import compute_largest_cluster, compute_cluster_statistics


def run_single_simulation(config, anti_agent_fraction, seed, rendering=0):
    """
    Run a single simulation with given anti-agent fraction.
    
    Args:
        config: Configuration dictionary
        anti_agent_fraction: Fraction of agents that are anti-agents (0.0 to 1.0)
        seed: Random seed for reproducibility
        rendering: 1 = show, 0 = hidden, -1 = no screen
        
    Returns:
        dict: Results with cluster metrics
    """
    # Set random seed
    np.random.seed(seed)
    import random
    random.seed(seed)
    
    # Create modified config with anti-agent fraction
    sim_config = config.copy()
    n_agents = config['number_of_agents']
    n_anti_agents = int(n_agents * anti_agent_fraction)
    n_normal_agents = n_agents - n_anti_agents
    
    # Set controller ratios
    if n_anti_agents == 0:
        sim_config['controller_1'] = 1.0
        sim_config['controller_2'] = 0.0
    elif n_normal_agents == 0:
        sim_config['controller_1'] = 0.0
        sim_config['controller_2'] = 1.0
    else:
        sim_config['controller_1'] = n_normal_agents / n_agents
        sim_config['controller_2'] = n_anti_agents / n_agents
    
    # Create experiment
    agent_controller = [NormalClusteringController, AntiClusteringController]
    agent_sensing = []
    
    try:
        exp = Experiment(sim_config, agent_controller, agent_sensing, ClusteringWorld, ClusteringAgent)
        
        # Run simulation
        exp.run(rendering)
        
        # Compute cluster metrics
        # Access the world through the experiment's world attribute
        # The world object should still be accessible after pygame.quit()
        world = exp.world
        if hasattr(world, 'get_object_grid'):
            objects_grid = world.get_object_grid()
            stats = compute_cluster_statistics(objects_grid)
            return stats
        else:
            print(f"Warning: World does not have get_object_grid method")
            return {'largest_cluster': 0, 'num_clusters': 0, 'mean_cluster_size': 0, 'total_objects': 0}
    except Exception as e:
        print(f"Error in simulation (fraction={anti_agent_fraction}, seed={seed}): {e}")
        import traceback
        traceback.print_exc()
        return {'largest_cluster': 0, 'num_clusters': 0, 'mean_cluster_size': 0, 'total_objects': 0}


def run_experiments(config_file='config_clustering.yaml', output_dir='results'):
    """
    Run experiments with different anti-agent fractions.
    
    Args:
        config_file: Path to configuration file
        output_dir: Directory to save results
    """
    # Load configuration
    with open(config_file, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    
    # Experiment parameters
    anti_agent_fractions = config.get('anti_agent_fractions', [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20])
    n_repetitions = config.get('n_repetitions', 30)
    
    print(f"Running experiments with {n_repetitions} repetitions per fraction...")
    print(f"Anti-agent fractions: {anti_agent_fractions}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Run experiments
    results = []
    
    total_sims = len(anti_agent_fractions) * n_repetitions
    sim_count = 0
    
    for f_aa in anti_agent_fractions:
        print(f"\nTesting anti-agent fraction: {f_aa:.3f} ({f_aa*100:.1f}%)")
        for rep in range(n_repetitions):
            sim_count += 1
            if (rep + 1) % 10 == 0 or rep == 0:
                print(f"  Repetition {rep + 1}/{n_repetitions} (Total progress: {sim_count}/{total_sims})")
            
            # Use a unique seed for each combination of fraction and repetition
            seed = hash((f_aa, rep)) % (2**31)  # Ensure seed is in valid range
            # Use rendering=-1 (HIDDEN) for batch experiments to avoid creating windows
            stats = run_single_simulation(config, f_aa, seed, rendering=-1)
            
            results.append({
                'anti_agent_fraction': f_aa,
                'repetition': rep,
                'largest_cluster': stats['largest_cluster'],
                'num_clusters': stats['num_clusters'],
                'mean_cluster_size': stats['mean_cluster_size'],
                'total_objects': stats['total_objects']
            })
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Save results
    results_file = os.path.join(output_dir, 'results.csv')
    df.to_csv(results_file, index=False)
    print(f"\nResults saved to {results_file}")
    
    # Compute statistics
    summary = df.groupby('anti_agent_fraction')['largest_cluster'].agg(['mean', 'std', 'min', 'max']).reset_index()
    summary_file = os.path.join(output_dir, 'summary.csv')
    summary.to_csv(summary_file, index=False)
    print(f"Summary saved to {summary_file}")
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY: Largest Cluster Size")
    print("="*60)
    print(summary.to_string(index=False))
    
    # Create plots
    plt.figure(figsize=(10, 6))
    
    # Plot mean with error bars
    plt.errorbar(
        summary['anti_agent_fraction'],
        summary['mean'],
        yerr=summary['std'],
        marker='o',
        capsize=5,
        label='Mean ± Std'
    )
    
    plt.xlabel('Anti-Agent Fraction', fontsize=12)
    plt.ylabel('Largest Cluster Size', fontsize=12)
    plt.title('Effect of Anti-Agents on Object Clustering', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    plot_file = os.path.join(output_dir, 'results.png')
    plt.savefig(plot_file, dpi=150)
    print(f"Plot saved to {plot_file}")
    
    # Box plot
    plt.figure(figsize=(12, 6))
    df.boxplot(column='largest_cluster', by='anti_agent_fraction', ax=plt.gca())
    plt.xlabel('Anti-Agent Fraction', fontsize=12)
    plt.ylabel('Largest Cluster Size', fontsize=12)
    plt.title('Distribution of Largest Cluster Size by Anti-Agent Fraction', fontsize=14)
    plt.suptitle('')  # Remove default title
    plt.tight_layout()
    
    boxplot_file = os.path.join(output_dir, 'boxplot.png')
    plt.savefig(boxplot_file, dpi=150)
    print(f"Box plot saved to {boxplot_file}")
    
    return df, summary


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run clustering experiments with anti-agents')
    parser.add_argument('--config', type=str, default='config_clustering.yaml',
                       help='Configuration file path')
    parser.add_argument('--output', type=str, default='results',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    df, summary = run_experiments(args.config, args.output)

