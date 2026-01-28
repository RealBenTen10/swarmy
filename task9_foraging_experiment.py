"""
Task 9: Foraging Experiment
Runs experiments with different swarm sizes and measures performance.
"""
import yaml
import sys
import numpy as np
import pandas as pd
from swarmy.experiment import Experiment
from controller.foraging_controller import ForagingController
from sensors.light_sensor import LightSensor
from sensors.foraging_bumper_sensor import ForagingBumperSensor
from world.foraging_world import ForagingWorld
from agent.foraging_agent import ForagingAgent


def run_single_experiment(swarm_size, config, max_timesteps, rendering=0):
    """
    Run a single experiment with given swarm size.
    
    Args:
        swarm_size: Number of robots in the swarm
        config: Configuration dictionary
        max_timesteps: Maximum number of simulation timesteps
        rendering: 1 = show, 0 = hidden, -1 = no screen
    
    Returns:
        Dictionary with performance metrics
    """
    # Update config for this experiment
    config_copy = config.copy()  # Work with a copy to avoid modifying original
    config_copy['number_of_agents'] = swarm_size
    config_copy['max_timestep'] = max_timesteps
    # Ensure controller ratios are set correctly
    config_copy['controller_1'] = 1.0
    if 'controller_2' in config_copy:
        config_copy['controller_2'] = 0.0
    
    # Create experiment
    agent_controller = [ForagingController]
    
    # Sensors: left light sensor, right light sensor, bumper sensor
    # Note: We need to create sensor classes, not lambda functions
    class LeftLightSensor(LightSensor):
        def __init__(self, agent, environment, config):
            super().__init__(agent, environment, config, angle_offset=-45)
    
    class RightLightSensor(LightSensor):
        def __init__(self, agent, environment, config):
            super().__init__(agent, environment, config, angle_offset=45)
    
    agent_sensing = [LeftLightSensor, RightLightSensor, ForagingBumperSensor]
    
    exp = Experiment(config_copy, agent_controller, agent_sensing, ForagingWorld, ForagingAgent)
    
    # Run experiment
    exp.run(rendering)
    
    # Get performance metrics from the environment
    # The environment is stored in exp.world
    environment = exp.world
    if hasattr(environment, 'get_performance_metrics'):
        metrics = environment.get_performance_metrics()
    else:
        metrics = {
            'objects_collected': 0,
            'objects_delivered': 0,
            'total_objects': config.get('n_objects', 50)
        }
    
    return metrics


def run_experiments(swarm_sizes, config, max_timesteps=2000, n_runs=5, rendering=0):
    """
    Run experiments for multiple swarm sizes.
    
    Args:
        swarm_sizes: List of swarm sizes to test
        config: Configuration dictionary
        max_timesteps: Maximum number of simulation timesteps per run
        n_runs: Number of runs per swarm size
        rendering: 1 = show, 0 = hidden
    
    Returns:
        DataFrame with results
    """
    results = []
    
    for swarm_size in swarm_sizes:
        print(f"\n{'='*60}")
        print(f"Running experiments for swarm size: {swarm_size}")
        print(f"{'='*60}")
        
        swarm_performances = []
        
        for run in range(n_runs):
            print(f"  Run {run + 1}/{n_runs}...", end=' ', flush=True)
            
            # Run experiment (config is already set up in run_single_experiment)
            metrics = run_single_experiment(swarm_size, config, max_timesteps, rendering)
            
            # Performance = objects delivered to home zone
            performance = metrics.get('objects_delivered', 0)
            swarm_performances.append(performance)
            
            print(f"Performance: {performance} objects delivered")
            
            results.append({
                'swarm_size': swarm_size,
                'run': run + 1,
                'objects_collected': metrics.get('objects_collected', 0),
                'objects_delivered': metrics.get('objects_delivered', 0),
                'total_objects': metrics.get('total_objects', 50),
                'performance': performance
            })
    
    return pd.DataFrame(results)


def main():
    """Main function to run foraging experiments."""
    # Load configuration
    with open('config.yaml', 'r') as file:
        config = yaml.load(file, Loader=yaml.FullLoader)
    
    # Get swarm sizes from command line arguments
    if len(sys.argv) > 1:
        # Parse swarm sizes from command line
        # Format: python task9_foraging_experiment.py 1 2 3 4 5 6 7 8 9 10
        swarm_sizes = [int(x) for x in sys.argv[1:]]
    else:
        # Default: all sizes from 1 to 10
        swarm_sizes = list(range(1, 11))
    
    print(f"Swarm sizes to test: {swarm_sizes}")
    
    # Experiment parameters
    max_timesteps = config.get('max_timestep', 2000)
    n_runs = 5  # Number of runs per swarm size for statistical significance
    rendering = 0  # 0 = hidden (faster), 1 = show visualization
    
    # Update config for foraging
    config['n_objects'] = 50  # Number of objects to collect
    config['rendering'] = rendering
    # Set controller ratios - all agents use the first (and only) controller
    config['controller_1'] = 1.0
    if 'controller_2' in config:
        config['controller_2'] = 0.0
    
    # Run experiments
    results_df = run_experiments(swarm_sizes, config, max_timesteps, n_runs, rendering)
    
    # Ensure results directory exists
    import os
    os.makedirs('results', exist_ok=True)
    
    # Save results
    results_file = 'results/task9_foraging_results.csv'
    results_df.to_csv(results_file, index=False)
    print(f"\nResults saved to {results_file}")
    
    # Calculate summary statistics
    summary = results_df.groupby('swarm_size')['performance'].agg([
        'mean', 'std', 'min', 'max'
    ]).reset_index()
    summary.columns = ['swarm_size', 'mean_performance', 'std_performance', 'min_performance', 'max_performance']
    
    summary_file = 'results/task9_foraging_summary.csv'
    summary.to_csv(summary_file, index=False)
    print(f"Summary saved to {summary_file}")
    
    # Print summary
    print("\n" + "="*60)
    print("Summary Statistics:")
    print("="*60)
    print(summary.to_string(index=False))
    
    return results_df, summary


if __name__ == "__main__":
    results_df, summary = main()
