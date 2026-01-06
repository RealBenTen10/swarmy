# Task 6: Object Clustering with Anti-Agents - Implementation Report

## Task Description

This implementation addresses **Task 6, Option (a)** from the assignment sheet: implementing object clustering (wood chip clustering) with reverse anti-agents. The task involves:

1. **Object Clustering**: Robots pick up objects and cluster them using probabilistic density-based behavior
2. **Anti-Agents**: A minority of robots with inverted probabilities (reverse anti-agents)
3. **Performance Testing**: Testing different percentages of anti-agents and measuring clustering performance

The goal is to investigate whether anti-agents can improve clustering performance, as found in the literature by Scheidler et al. [1, 2].

## Implementation Overview

### Architecture

The implementation follows the existing `swarmy` framework structure and extends it with:

- **Grid-based world** for discrete object placement
- **Density-based probabilistic behavior** for normal agents
- **Inverted probabilistic behavior** for anti-agents
- **Cluster analysis** using connected components
- **Batch experiment framework** for statistical analysis

### Key Components

#### 1. World Implementation (`world/clustering_world.py`)

The `ClusteringWorld` class extends the base `Environment` class to manage objects on a discrete grid:

- **Grid System**: 100×100 discrete grid overlaid on the continuous world (500×500 pixels)
- **Object Management**: 
  - Objects are represented as 1s in a 2D numpy array
  - Initial random placement of objects
  - Methods for picking up and dropping objects
- **Density Calculation**: 
  - Uses Moore neighborhood (3×3 area with vision_radius=1)
  - Calculates local object density for probabilistic decisions
- **Visualization**: Objects rendered as brown circles on the grid

**Key Methods**:
- `initialize_objects(n_objects)`: Randomly places objects on the grid
- `get_local_density(grid_x, grid_y)`: Returns density in local neighborhood
- `pick_object(grid_x, grid_y)`: Removes object from grid
- `drop_object(grid_x, grid_y)`: Places object on grid
- `get_object_grid()`: Returns copy of object grid for analysis

#### 2. Normal Agent Controller (`controller/normal_clustering_controller.py`)

Implements standard clustering behavior with density-dependent probabilities:

**Behavior**:
- **Not Carrying**: 
  - Pick probability: `p_pick = p_pick_base × (1 - normalized_density)`
  - Higher probability in sparse areas (low density)
- **Carrying**: 
  - Drop probability: `p_drop = p_drop_base + (1 - p_drop_base) × normalized_density`
  - Higher probability in dense areas (high density)

**Movement**: Random walk with occasional turns (10% chance per step)

#### 3. Anti-Agent Controller (`controller/anti_clustering_controller.py`)

Implements reverse behavior with inverted probabilities:

**Behavior**:
- **Not Carrying**: 
  - Pick probability: `p_pick = 1 - [p_pick_base × (1 - normalized_density)]`
  - Higher probability in dense areas (inverted)
- **Carrying**: 
  - Drop probability: `p_drop = 1 - [p_drop_base + (1 - p_drop_base) × normalized_density]`
  - Higher probability in sparse areas (inverted)

**Movement**: Same random walk as normal agents

#### 4. Agent Class (`agent/clustering_agent.py`)

Extends the base `Agent` class to track carrying state:

- `carrying`: Boolean flag indicating if agent is carrying an object
- Tracks state for pick/drop decisions

#### 5. Cluster Metrics (`utils/cluster_metrics.py`)

Utility functions for analyzing clustering performance:

- `compute_largest_cluster(objects_grid)`: Finds size of largest connected component
- `compute_cluster_statistics(objects_grid)`: Returns comprehensive statistics:
  - Largest cluster size
  - Number of clusters
  - Mean cluster size
  - Total objects

Uses `scipy.ndimage.label` with 8-connectivity (Moore neighborhood) for cluster detection.

#### 6. Experiment Framework (`experiment_clustering.py`)

Batch experiment system for testing different anti-agent fractions:

**Features**:
- Runs multiple simulations with different anti-agent fractions
- Multiple repetitions per fraction for statistical significance
- Collects cluster metrics for each run
- Generates CSV files with results
- Creates visualization plots (error bars and box plots)
- Handles errors gracefully

**Parameters Tested**:
- Anti-agent fractions: [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
- 30 repetitions per fraction (210 total simulations)
- 10,000 timesteps per simulation

**Output**:
- `results.csv`: Detailed results for each simulation
- `summary.csv`: Aggregated statistics (mean, std, min, max)
- `results.png`: Plot showing mean largest cluster size vs anti-agent fraction
- `boxplot.png`: Distribution of results by fraction

#### 7. Visualization Script (`workspace_clustering.py`)

Single simulation visualization tool:
- Runs one simulation with pygame visualization
- Shows agents and objects in real-time
- Prints final cluster statistics
- Useful for debugging and understanding behavior

## Implementation Details

### Probability Calculations

**Normal Agents**:
```
If not carrying:
    p_pick = 0.1 × (1 - density_normalized)
    # Higher in sparse areas

If carrying:
    p_drop = 0.1 + 0.9 × density_normalized
    # Higher in dense areas
```

**Anti-Agents** (Reverse):
```
If not carrying:
    p_pick_normal = 0.1 × (1 - density_normalized)
    p_pick = 1 - p_pick_normal
    # Higher in dense areas (inverted)

If carrying:
    p_drop_normal = 0.1 + 0.9 × density_normalized
    p_drop = 1 - p_drop_normal
    # Higher in sparse areas (inverted)
```

### Grid System

- **World Coordinates**: Continuous (0-500 pixels)
- **Grid Coordinates**: Discrete (0-99 cells)
- **Cell Size**: 5 pixels per cell (500/100)
- **Conversion**: `grid_x = int(world_x / cell_size)`

### Density Calculation

- **Neighborhood**: Moore neighborhood (3×3 cells with vision_radius=1)
- **Normalization**: Density divided by maximum possible (9 objects)
- **Boundary Handling**: Clipped to grid boundaries

### Cluster Detection

- **Method**: Connected components analysis
- **Connectivity**: 8-connectivity (Moore neighborhood)
- **Library**: `scipy.ndimage.label`
- **Metric**: Largest cluster size (number of objects in largest component)

## File Structure

```
swarmy/
├── agent/
│   └── clustering_agent.py          # Agent with carrying state
├── controller/
│   ├── normal_clustering_controller.py    # Normal agent behavior
│   └── anti_clustering_controller.py      # Anti-agent behavior
├── world/
│   └── clustering_world.py                # Grid-based world with objects
├── utils/
│   └── cluster_metrics.py                  # Cluster analysis functions
├── experiment_clustering.py                # Batch experiment script
├── workspace_clustering.py                 # Single simulation visualization
├── config_clustering.yaml                  # Configuration file
├── requirements.txt                        # Python dependencies
└── readme.md                               # Setup instructions
```

## Configuration Parameters

Key parameters in `config_clustering.yaml`:

- **World**: 500×500 pixels, 100×100 grid
- **Objects**: 400 initial objects (wood chips)
- **Agents**: 100 total agents
- **Vision**: Radius 1 (3×3 neighborhood)
- **Probabilities**: Base pick/drop = 0.1
- **Simulation**: 10,000 timesteps
- **Experiments**: 7 fractions × 30 repetitions = 210 simulations

## Usage Instructions

### 1. Installation

```bash
pip install -r requirements.txt
```

Dependencies:
- numpy >= 1.20.0
- matplotlib >= 3.3.0
- scipy >= 1.7.0
- pandas >= 1.3.0
- pyyaml >= 5.4.0
- pygame >= 2.0.0

### 2. Quick Test (Single Simulation)

```bash
python workspace_clustering.py
```

- Opens pygame window with visualization
- Shows agents (triangles) and objects (brown circles)
- Press ESC to exit early
- Prints final cluster statistics

### 3. Batch Experiments

```bash
python experiment_clustering.py
```

This will:
- Run all configured anti-agent fractions
- Perform 30 repetitions per fraction
- Generate results in `results/` directory
- Create plots and CSV files

**Output Files**:
- `results/results.csv`: All simulation results
- `results/summary.csv`: Aggregated statistics
- `results/results.png`: Mean performance plot
- `results/boxplot.png`: Distribution plot

### 4. Custom Configuration

Edit `config_clustering.yaml` to adjust:
- Number of agents
- Number of objects
- Grid size
- Simulation length
- Anti-agent fractions to test
- Number of repetitions

## Results and Findings

### Performance Metric

The primary metric is **largest cluster size** - the number of objects in the largest connected component after the simulation completes.

### Expected Behavior

Based on literature [1, 2]:
- **0% anti-agents**: Baseline clustering performance
- **Low percentages (1-5%)**: Potential improvement in clustering
- **Higher percentages (10-20%)**: May degrade performance

### Statistical Analysis

The experiment framework:
- Runs 30 repetitions per fraction for statistical significance
- Computes mean, standard deviation, min, and max
- Generates visualizations showing trends
- Enables hypothesis testing

## Technical Challenges and Solutions

### 1. Grid-World Integration

**Challenge**: Integrating discrete grid with continuous pygame world

**Solution**: 
- Separate grid representation (numpy array)
- Coordinate conversion functions (`world_to_grid`, `grid_to_world`)
- Grid overlay on continuous space

### 2. Probability Inversion

**Challenge**: Correctly implementing inverted probabilities for anti-agents

**Solution**:
- Explicit calculation: `p_inverted = 1 - p_normal`
- Ensures probabilities remain in [0, 1] range
- Maintains symmetry with normal agents

### 3. Batch Experiment Efficiency

**Challenge**: Running 210 simulations efficiently

**Solution**:
- Use `rendering=-1` (HIDDEN) for batch runs
- Avoids window creation overhead
- Proper pygame lifecycle management
- Error handling to prevent crashes

### 4. Cluster Detection

**Challenge**: Accurately detecting connected clusters

**Solution**:
- Use scipy's `ndimage.label` with 8-connectivity
- Matches Moore neighborhood used for density
- Efficient and accurate component labeling

## Code Quality

### Error Handling

- Try-except blocks in experiment loop
- Graceful degradation on errors
- Warning messages for missing methods
- Continues execution even if individual simulations fail

### Code Organization

- Modular design following framework structure
- Separation of concerns (world, agents, controllers, metrics)
- Reusable utility functions
- Clear documentation and comments

### Performance Optimizations

- Grid-based representation (O(1) object access)
- Efficient density calculation (local neighborhood only)
- Batch processing without visualization overhead
- NumPy operations for vectorized computations

## Testing and Validation

### Unit Testing Approach

1. **World**: Verify object placement, pick/drop operations
2. **Controllers**: Test probability calculations
3. **Metrics**: Validate cluster detection
4. **Integration**: End-to-end simulation runs

### Validation Steps

1. ✅ Objects are placed randomly on grid
2. ✅ Agents can pick up and drop objects
3. ✅ Density calculation works correctly
4. ✅ Probabilities are in valid range [0, 1]
5. ✅ Cluster detection finds connected components
6. ✅ Batch experiments complete successfully
7. ✅ Results are saved correctly
8. ✅ Visualizations are generated

## Future Improvements

Potential enhancements:

1. **Adaptive Probabilities**: Make probabilities more sensitive to density
2. **Multiple Object Types**: Different object types with different behaviors
3. **Communication**: Agents sharing information about clusters
4. **Dynamic Anti-Agent Ratio**: Adaptive ratio based on performance
5. **Alternative Metrics**: Spatial variance, cluster count, etc.
6. **Parameter Sweeps**: Test different probability bases, vision radii
7. **Real-time Visualization**: Show clustering progress during batch runs

## Conclusion

This implementation successfully:

1. ✅ Implements object clustering with probabilistic density-based behavior
2. ✅ Adds reverse anti-agents with inverted probabilities
3. ✅ Tests different percentages of anti-agents (0% to 20%)
4. ✅ Measures performance using largest cluster size
5. ✅ Performs statistical analysis with multiple repetitions
6. ✅ Generates comprehensive results and visualizations
7. ✅ Follows the swarmy framework architecture
8. ✅ Provides clear documentation and usage instructions

The code is ready for experimentation and can be used to investigate the counterintuitive effect of anti-agents on clustering performance, as described in the literature.

## References

[1] Scheidler, A., Merkle, D., & Middendorf, M. (2013). Swarm controlled emergence for ant clustering. International Journal of Intelligent Computing and Cybernetics, 6(1), 62-82.

[2] Merkle, D., Middendorf, M., & Scheidler, A. (2007). Swarm controlled emergence-designing an anti-clustering ant system. In IEEE Swarm Intelligence Symposium (pp. 242-249). IEEE.

## Appendix: Key Code Snippets

### Probability Calculation (Normal Agent)

```python
if not self.agent.carrying:
    # Pick in sparse areas
    p_pick = self.p_pick_base * (1 - normalized_density)
    if np.random.rand() < p_pick:
        if self.agent.environment.pick_object(grid_x, grid_y):
            self.agent.carrying = True
else:
    # Drop in dense areas
    p_drop = self.p_drop_base + (1 - self.p_drop_base) * normalized_density
    if np.random.rand() < p_drop:
        if self.agent.environment.drop_object(grid_x, grid_y):
            self.agent.carrying = False
```

### Probability Calculation (Anti-Agent)

```python
if not self.agent.carrying:
    # INVERTED: Pick in dense areas
    p_pick_normal = self.p_pick_base * (1 - normalized_density)
    p_pick = 1 - p_pick_normal  # Invert
    if np.random.rand() < p_pick:
        if self.agent.environment.pick_object(grid_x, grid_y):
            self.agent.carrying = True
else:
    # INVERTED: Drop in sparse areas
    p_drop_normal = self.p_drop_base + (1 - self.p_drop_base) * normalized_density
    p_drop = 1 - p_drop_normal  # Invert
    if np.random.rand() < p_drop:
        if self.agent.environment.drop_object(grid_x, grid_y):
            self.agent.carrying = False
```

### Cluster Detection

```python
from scipy import ndimage

def compute_largest_cluster(objects_grid):
    labeled, num_features = ndimage.label(objects_grid, structure=np.ones((3, 3)))
    if num_features == 0:
        return 0
    sizes = ndimage.sum(objects_grid, labeled, range(1, num_features + 1))
    return int(np.max(sizes))
```

---

**Implementation Date**: 2025
**Framework**: Swarmy (pygame-based simulator)
**Task**: CRS6 - Task 6 Option (a): Object Clustering with Anti-Agents

