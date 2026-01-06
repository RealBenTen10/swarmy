"""
Workspace script for running a single clustering simulation with visualization.
Use this to visualize the clustering behavior.
"""
import yaml
from swarmy.experiment import Experiment

# Load configuration
with open('config_clustering.yaml', 'r') as file:
    config = yaml.load(file, Loader=yaml.FullLoader)

# Set rendering on for visualization
config['rendering'] = 1

# Set anti-agent fraction (0.0 = all normal, 1.0 = all anti-agents)
anti_agent_fraction = 0.05  # 5% anti-agents

# Calculate controller ratios
n_agents = config['number_of_agents']
n_anti_agents = int(n_agents * anti_agent_fraction)
n_normal_agents = n_agents - n_anti_agents

if n_anti_agents == 0:
    config['controller_1'] = 1.0
    config['controller_2'] = 0.0
elif n_normal_agents == 0:
    config['controller_1'] = 0.0
    config['controller_2'] = 1.0
else:
    config['controller_1'] = n_normal_agents / n_agents
    config['controller_2'] = n_anti_agents / n_agents

# Import implementations
from controller.normal_clustering_controller import NormalClusteringController
from controller.anti_clustering_controller import AntiClusteringController
from world.clustering_world import ClusteringWorld
from agent.clustering_agent import ClusteringAgent

# Create experiment
agent_controller = [NormalClusteringController, AntiClusteringController]
agent_sensing = []

exp = Experiment(config, agent_controller, agent_sensing, ClusteringWorld, ClusteringAgent)

# Run simulation with visualization
print(f"Running simulation with {anti_agent_fraction*100:.1f}% anti-agents")
print("Press ESC to exit early")
exp.run(1)  # rendering = 1 (show simulation)

# Compute and print final cluster statistics
world = exp.world
if hasattr(world, 'get_object_grid'):
    from utils.cluster_metrics import compute_cluster_statistics
    stats = compute_cluster_statistics(world.get_object_grid())
    print("\nFinal Cluster Statistics:")
    print(f"  Largest cluster size: {stats['largest_cluster']}")
    print(f"  Number of clusters: {stats['num_clusters']}")
    print(f"  Mean cluster size: {stats['mean_cluster_size']:.2f}")
    print(f"  Total objects: {stats['total_objects']}")

