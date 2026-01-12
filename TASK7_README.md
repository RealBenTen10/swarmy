# Task 7: Locust Swarm Simulation

This implementation completes all subtasks for the locust swarm simulation on a ring.

## Files

- `locust_swarm.py`: Core simulation module with all the locust swarm dynamics
- `task7_locust.py`: Main script that runs all tasks and generates plots

## Implementation Details

### Task 7.1a: Basic Swarm Dynamics
- Implements locust swarm on a ring with:
  - Position x ∈ [0,1) with modulo 1 arithmetic
  - Velocity v ∈ {-0.001, +0.001}
  - Parameters: C=1, r=0.045, P=0.015, N=20
- Neighborhood and majority rule: locusts flip direction if majority of neighbors move opposite
- Spontaneous switching: each locust flips with probability P=0.015
- Synchronous update: all velocities updated simultaneously
- Generates plot: `L_t` vs `t` for one run (500 steps)

### Task 7.1b: Transition Histogram
- Runs 1000 independent simulations (500 steps each)
- Builds 2D transition matrix A[L_t][L_{t+1}]
- Plots heatmap showing transition frequencies
- Output: `task7_1b_transition_histogram.png`

### Task 7.1c: Reduced Markov Model
- Computes state occurrence counts M[L]
- Normalizes transitions to probabilities P_{i,j} = A[i][j] / M[i]
- Simulates 1D Markov chain using transition probabilities
- Compares full model vs reduced Markov model
- Output: `task7_1c_markov_comparison.png`

### Task 7.2: Global Switching Measurement
- Tests variable swarm sizes: N ∈ {20, 30, 40, ..., 150}
- Defines zones:
  - Zone A: L > 0.7N
  - Zone B: 0.3N ≤ L ≤ 0.7N
  - Zone C: L < 0.3N
- Tracks global switches: transitions from one extreme (A or C) to the other via zone B
- Measures switch durations (time spent in B before switching)
- Plots:
  - Average switch time vs swarm size N
  - Number of switches vs swarm size N
- Output: `task7_2_global_switching.png`

## Usage

Run all tasks:
```bash
python task7_locust.py
```

This will:
1. Create a `results/` directory
2. Run all four tasks sequentially
3. Generate all required plots in the `results/` directory

## Parameters

Default parameters (can be modified in `task7_locust.py`):
- `r = 0.045`: Perception range
- `P = 0.015`: Spontaneous flip probability
- `speed = 0.001`: Movement speed
- `C = 1.0`: Ring circumference
- `N = 20`: Base swarm size (varies in Task 7.2)

## Output Files

All results are saved in the `results/` directory:
- `task7_1a_Lt_vs_t.png`: Basic dynamics plot
- `task7_1b_transition_histogram.png`: Transition histogram heatmap
- `task7_1c_markov_comparison.png`: Full vs Markov model comparison
- `task7_2_global_switching.png`: Global switching analysis

## Code Structure

### LocustSwarm Class
Main simulation class that handles:
- Initialization with random positions and velocities
- Ring distance calculations
- Neighborhood detection
- Single time step updates (majority rule + spontaneous switching)
- Full simulation runs

### Helper Functions
- `simulate_full_swarm()`: Wrapper for full swarm simulation
- `gather_transitions()`: Collects transition data from multiple runs
- `compute_transition_probabilities()`: Converts counts to probabilities
- `simulate_markov_chain()`: Simulates reduced 1D Markov model
- `measure_global_switches()`: Measures global switching behavior

## Notes

- All simulations use random seeds for reproducibility
- The implementation follows the exact specifications from the task description
- Synchronous updates ensure no order bias
- Ring topology is handled correctly with modulo 1 arithmetic
- State machine for global switching correctly tracks zone transitions




----------------------------------------------------------------
IMLEMNTATION - TASK 7
----------------------------------------------------------------


## Overview
This project implements a locust swarm simulation on a ring and solves all subtasks of Task 7, including dimension reduction and global switching analysis.[1]

## Files
- `locust_swarm.py`: Core module implementing the locust swarm dynamics on a ring.[1]
- `task7_locust.py`: Main script that runs all subtasks and generates all plots.[1]

## How It Works
- Simulates locusts moving on a ring with positions in \([0,1)\) and velocities \(\pm 0.001\), with perception range \(r = 0.045\), spontaneous flip probability \(P = 0.015\), and base swarm size \(N = 20\).[1]
- Implements:
  - Basic dynamics and plot of left-goers \(L_t\) over time (Task 7.1a).[1]
  - Transition histogram and 2D matrix \(A[L_t][L_{t+1}]\) from many runs (Task 7.1b).[1]
  - Reduced 1D Markov model using transition probabilities and comparison to the full model (Task 7.1c).[1]
  - Global switching analysis for varying swarm sizes \(N \in \{20, 30, \dots, 150\}\), including zones A/B/C and switch time statistics (Task 7.2).[1]

## Usage
Run all tasks with:
```bash
python task7_locust.py
```
This will:
1. Create a `results/` directory (if it does not exist).[1]
2. Run Tasks 7.1a–7.2 sequentially.[1]
3. Save all plots into the `results/` directory.[1]

## Parameters
Default parameters (modifiable in `task7_locust.py`):[1]
- `r = 0.045` – perception range  
- `P = 0.015` – spontaneous flip probability  
- `speed = 0.001` – locust speed  
- `C = 1.0` – ring circumference  
- `N = 20` – base swarm size (varied in Task 7.2)[1]

## Output
All output files are written to `results/`:[1]
- `task7_1a_Lt_vs_t.png` – left-goers \(L_t\) vs time for one run.  
- `task7_1b_transition_histogram.png` – transition histogram heatmap.[1]
- `task7_1c_markov_comparison.png` – full model vs Markov model trajectory comparison.[1]
- `task7_2_global_switching.png` – average switch time and number of switches vs swarm size.[1]

