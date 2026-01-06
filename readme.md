# Swarmy - the simple simulator
`swarmy` is a [pygame](https://www.pygame.org/news) based simulator.

## Task 6: Object Clustering with Anti-Agents

This implementation implements **Task 6 option (a)**: Object clustering with reverse anti-agents.

### Environment Setup

Install required dependencies:

```bash
pip install numpy matplotlib scipy pandas pyyaml pygame
```

### Running the Clustering Experiment

#### 1. Run Batch Experiments (Option C)

To test different percentages of anti-agents and measure performance:

```bash
python experiment_clustering.py
```

This will:
- Run simulations with different anti-agent fractions (0%, 1%, 2%, 5%, 10%, 15%, 20%)
- Perform 30 repetitions per fraction for statistical significance
- Generate results in the `results/` directory:
  - `results.csv`: Detailed results for each run
  - `summary.csv`: Summary statistics (mean, std, min, max)
  - `results.png`: Plot showing mean largest cluster size vs anti-agent fraction
  - `boxplot.png`: Box plot showing distribution of results

#### 2. Visualize a Single Simulation

To watch a single simulation with visualization:

```bash
python workspace_clustering.py
```

This will run a single simulation with visualization. You can modify the `anti_agent_fraction` variable in `workspace_clustering.py` to test different percentages.

Press ESC to exit early.

### Configuration

Edit `config_clustering.yaml` to adjust parameters:

- `number_of_agents`: Total number of robots (default: 100)
- `n_objects`: Number of objects/wood chips (default: 400)
- `grid_size`: Size of discrete grid (default: 100x100)
- `max_timestep`: Simulation duration (default: 10000)
- `p_pick_base`: Base probability for picking objects (default: 0.1)
- `p_drop_base`: Base probability for dropping objects (default: 0.1)
- `anti_agent_fractions`: List of fractions to test (default: [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20])
- `n_repetitions`: Number of repetitions per fraction (default: 30)

### Implementation Details

- **Normal Agents**: Pick objects in sparse areas (low density), drop in dense areas (high density)
- **Anti-Agents**: Invert probabilities - pick in dense areas, drop in sparse areas
- **Performance Metric**: Largest cluster size (number of objects in the largest connected component)
- **Cluster Detection**: Uses scipy.ndimage.label with 8-connectivity (Moore neighborhood)

### Project Structure

```
.
+-- swarmy/              # Core simulator framework
+-- controller/
|   +-- normal_clustering_controller.py    # Normal agent controller
|   +-- anti_clustering_controller.py       # Anti-agent controller
+-- world/
|   +-- clustering_world.py                 # World with objects
+-- agent/
|   +-- clustering_agent.py                # Agent with carrying state
+-- utils/
|   +-- cluster_metrics.py                 # Cluster computation utilities
+-- experiment_clustering.py               # Batch experiment script
+-- workspace_clustering.py                # Single simulation visualization
+-- config_clustering.yaml                 # Configuration file
```

## General Swarmy Usage

Run `python3 workspace.py` to start the simulator. By default you are able control one robot using the arrow-keys. 
Use the `config.yaml` to set parameters such as size of the enviornment or the number of agens.
 To implement your own controllers, you can use the template in `my_controller.py` which overwrites the abstract method of the swarmy internal Actuation class. To implement your own sensors, you can use the template in `my_sensors.py` which overwrites the abstract method of the swarmy internal perception class. Static objects, like walls, or dynamic objects in the environment should be implemented in `my_world.py` which overwrites the abstract method of swarmys internal environment class. In the course of the exercises, different worlds, controllers or sensors may be tested. In particular, different types of sensors are used at the same time. To keep it well organized, it is highly recommended to implement a separate class for each controller, world and sensor and to import the classes you want to use in the respective runs in `workspace.py`.
 
Don't forget to import your implemented sensors, world and controller to `workspace.py`:

```
from controller.my_controller import MyController
from Sensors.my_sensors import MySensor
from world.my_world import my_environment
```

## One possible file structure
```
.
+-- swarmy 
+-- controller
|   +-- my_first_controller.py
|   +-- my_second_controller.py
|   +-- ...
+-- world
|   +-- my_first_world.py
|   +-- my_second_world.py
|   +-- ...
+-- sensor
|   +-- my_first_sensor.py
|   +-- my_second_sensor.py
|   +-- ...
+-- agent
|   +-- my_agent.py
++-- workspace.py
```

- `swarmy` - the main folder of the simulator (as a user you should not care about it)
- `controller` - the folder for the controller which includes your controller implementations, it overwrites the abstract methods in Actuation class
- `world` - the main folder for implementing your world, it overwrites the abstract methods in Environment class, you can implement static and dynamic objects
- `sensor` - folder implements the sensor
- `agent` - folder implementing the agent (the robot)
- `workspace.py` - example on how to invoke the simulator

## Credit
This simulator is based on `swarmy` by Samer Al-Magazachi. The original version can be found on [`original_version`](https://github.com/tilly111/swarmy/tree/original_version).
