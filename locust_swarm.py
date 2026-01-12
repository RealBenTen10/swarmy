"""
Locust Swarm Simulation on a Ring
Implements the locust swarm dynamics model as described in Task 7.
"""

import numpy as np
import random
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict


class LocustSwarm:
    """
    Simulates a swarm of locusts moving on a ring.
    Each locust has a position x ∈ [0,1) and velocity v ∈ {-0.001, +0.001}
    """
    
    def __init__(self, N: int = 20, r: float = 0.045, P: float = 0.015, 
                 speed: float = 0.001, C: float = 1.0, seed: int = None):
        """
        Initialize the locust swarm.
        
        Args:
            N: Number of locusts
            r: Perception range
            P: Spontaneous flip probability
            speed: Speed of movement (default 0.001)
            C: Ring circumference (default 1.0)
            seed: Random seed for reproducibility
        """
        self.N = N
        self.r = r
        self.P = P
        self.speed = speed
        self.C = C
        
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        # Initialize positions uniformly in [0, 1)
        self.x = np.random.uniform(0, 1, N)
        
        # Initialize velocities: -1 or +1 (will be scaled by speed)
        self.v = np.random.choice([-1, 1], N) * speed
        
        # Store history
        self.L_history = []  # Number of left-going locusts over time
    
    def ring_distance(self, x1: float, x2: float) -> float:
        """
        Compute the shortest distance between two points on a ring.
        
        Args:
            x1, x2: Positions on the ring [0, 1)
            
        Returns:
            Shortest distance on the ring
        """
        diff = abs(x1 - x2)
        return min(diff, 1.0 - diff)
    
    def get_neighbors(self, i: int) -> List[int]:
        """
        Get indices of locusts within perception range r of locust i.
        
        Args:
            i: Index of the locust
            
        Returns:
            List of neighbor indices
        """
        neighbors = []
        for j in range(self.N):
            if i != j:
                dist = self.ring_distance(self.x[i], self.x[j])
                if dist <= self.r:
                    neighbors.append(j)
        return neighbors
    
    def step(self):
        """
        Perform one time step of the simulation.
        Implements:
        1. Neighborhood and majority rule
        2. Spontaneous switching
        3. Synchronous update of velocities
        4. Update positions
        """
        # Compute flip decisions for all locusts
        flip_decisions = [False] * self.N
        
        for i in range(self.N):
            # Get neighbors
            neighbors = self.get_neighbors(i)
            
            if len(neighbors) > 0:
                # Count left and right neighbors
                left_count = sum(1 for j in neighbors if self.v[j] < 0)
                right_count = len(neighbors) - left_count
                
                # Majority rule: flip if majority moves opposite to v_i
                if self.v[i] < 0:  # Moving left
                    if right_count > left_count:  # Majority moves right
                        flip_decisions[i] = True
                else:  # Moving right
                    if left_count > right_count:  # Majority moves left
                        flip_decisions[i] = True
            
            # Spontaneous switching
            if random.random() < self.P:
                flip_decisions[i] = True
        
        # Synchronous update: flip all velocities that need to flip
        for i in range(self.N):
            if flip_decisions[i]:
                self.v[i] = -self.v[i]
        
        # Update positions
        self.x = (self.x + self.v) % 1.0
        
        # Record number of left-going locusts
        L_t = sum(1 for v in self.v if v < 0)
        self.L_history.append(L_t)
    
    def simulate(self, T: int) -> List[int]:
        """
        Run simulation for T time steps.
        
        Args:
            T: Number of time steps
            
        Returns:
            List of L_t values (number of left-going locusts at each time step)
        """
        self.L_history = []
        for _ in range(T):
            self.step()
        return self.L_history.copy()
    
    def get_L(self) -> int:
        """Get current number of left-going locusts."""
        return sum(1 for v in self.v if v < 0)


def simulate_full_swarm(N: int, T: int, params: Dict) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Simulate the full swarm dynamics.
    
    Args:
        N: Number of locusts
        T: Number of time steps
        params: Dictionary with parameters (r, P, speed, C, seed)
        
    Returns:
        Tuple of (positions history, velocities history, L_t history)
    """
    r = params.get('r', 0.045)
    P = params.get('P', 0.015)
    speed = params.get('speed', 0.001)
    C = params.get('C', 1.0)
    seed = params.get('seed', None)
    
    swarm = LocustSwarm(N=N, r=r, P=P, speed=speed, C=C, seed=seed)
    
    # Store full history
    x_history = [swarm.x.copy()]
    v_history = [swarm.v.copy()]
    L_history = []
    
    for t in range(T):
        swarm.step()
        x_history.append(swarm.x.copy())
        v_history.append(swarm.v.copy())
        L_history.append(swarm.get_L())
    
    return np.array(x_history), np.array(v_history), L_history


def gather_transitions(N: int, n_runs: int, T: int, params: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gather transition data from multiple simulation runs.
    
    Args:
        N: Number of locusts
        n_runs: Number of independent simulation runs
        T: Number of time steps per run
        params: Simulation parameters
        
    Returns:
        Tuple of (A: transition count matrix, M: state occurrence counts)
    """
    # Initialize transition matrix A[L_t][L_{t+1}] and state counts M[L]
    A = np.zeros((N + 1, N + 1), dtype=int)
    M = np.zeros(N + 1, dtype=int)
    
    for run in range(n_runs):
        # Use different seed for each run
        run_params = params.copy()
        run_params['seed'] = params.get('seed', 0) + run
        
        swarm = LocustSwarm(N=N, r=params.get('r', 0.045), 
                          P=params.get('P', 0.015),
                          speed=params.get('speed', 0.001),
                          C=params.get('C', 1.0),
                          seed=run_params['seed'])
        
        L_prev = swarm.get_L()
        M[L_prev] += 1
        
        for t in range(T):
            swarm.step()
            L_curr = swarm.get_L()
            
            # Record transition
            A[L_prev, L_curr] += 1
            M[L_curr] += 1
            
            L_prev = L_curr
    
    return A, M


def compute_transition_probabilities(A: np.ndarray, M: np.ndarray) -> np.ndarray:
    """
    Compute transition probability matrix from transition counts and state occurrences.
    
    Args:
        A: Transition count matrix A[i][j]
        M: State occurrence counts M[i]
        
    Returns:
        Transition probability matrix P[i][j]
    """
    N = A.shape[0] - 1
    P = np.zeros((N + 1, N + 1))
    
    for i in range(N + 1):
        if M[i] > 0:
            P[i, :] = A[i, :] / M[i]
        else:
            # If state i never occurred, set uniform distribution
            P[i, :] = 1.0 / (N + 1)
    
    return P


def simulate_markov_chain(P: np.ndarray, T: int, L0: int = None, seed: int = None) -> List[int]:
    """
    Simulate the reduced 1D Markov chain model.
    
    Args:
        P: Transition probability matrix
        T: Number of time steps
        L0: Initial state (if None, chosen randomly from observed states)
        seed: Random seed
        
    Returns:
        List of L_t values
    """
    if seed is not None:
        np.random.seed(seed)
    
    N = P.shape[0] - 1
    
    # Choose initial state
    if L0 is None:
        # Choose from states that have non-zero probability
        valid_states = [i for i in range(N + 1) if np.sum(P[:, i]) > 0]
        if len(valid_states) == 0:
            L0 = N // 2  # Default to middle
        else:
            L0 = np.random.choice(valid_states)
    
    L_history = [L0]
    L_curr = L0
    
    for t in range(T):
        # Sample next state from probability distribution P[L_curr, :]
        # Use cumulative distribution for sampling
        cumsum = np.cumsum(P[L_curr, :])
        r = np.random.random()
        L_next = np.searchsorted(cumsum, r)
        L_next = min(L_next, N)  # Ensure within bounds
        
        L_history.append(L_next)
        L_curr = L_next
    
    return L_history


def measure_global_switches(N: int, params: Dict, n_runs: int = 20, T: int = 5000) -> List[float]:
    """
    Measure global switching times for a given swarm size N.
    
    Args:
        N: Swarm size
        params: Simulation parameters
        n_runs: Number of independent runs
        T: Number of time steps per run
        
    Returns:
        List of switch durations (time spent in zone B before switching)
    """
    switch_durations = []
    
    for run in range(n_runs):
        run_params = params.copy()
        run_params['seed'] = params.get('seed', 0) + run * 1000 + N
        
        swarm = LocustSwarm(N=N, r=params.get('r', 0.045),
                          P=params.get('P', 0.015),
                          speed=params.get('speed', 0.001),
                          C=params.get('C', 1.0),
                          seed=run_params['seed'])
        
        # Zone thresholds
        zone_A_threshold = 0.7 * N
        zone_C_threshold = 0.3 * N
        
        # State machine variables
        zone_prev = None
        zone_entry_source = None
        counter = 0
        
        for t in range(T):
            L_t = swarm.get_L()
            
            # Determine current zone
            if L_t > zone_A_threshold:
                current_zone = 'A'
            elif L_t < zone_C_threshold:
                current_zone = 'C'
            else:
                current_zone = 'B'
            
            # State machine logic
            if current_zone in ['A', 'C']:
                # In zone A or C
                if zone_prev == 'B' and zone_entry_source is not None:
                    # Just left zone B
                    # Check if we switched to the opposite zone
                    if (current_zone == 'A' and zone_entry_source == 'C') or \
                       (current_zone == 'C' and zone_entry_source == 'A'):
                        # Global switch: went from one extreme to the other via B
                        switch_durations.append(counter)
                    # Otherwise discard (went back to same zone we came from)
                
                # Reset for being in A or C
                counter = 0
                zone_prev = current_zone
                zone_entry_source = None
            
            elif current_zone == 'B':
                # In zone B
                if zone_prev != 'B':
                    # Just entered B from A or C
                    zone_entry_source = zone_prev
                    counter = 0
                else:
                    # Staying in B
                    counter += 1
                
                zone_prev = 'B'
            
            swarm.step()
    
    return switch_durations
