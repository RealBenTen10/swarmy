"""
Task 7: Locust Swarm Simulation
Implements all subtasks:
- 7.1a: Basic swarm dynamics and plot L_t vs t
- 7.1b: Transition histogram
- 7.1c: Reduced Markov model
- 7.2: Global switching measurement
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from locust_swarm import (
    LocustSwarm, simulate_full_swarm, gather_transitions,
    compute_transition_probabilities, simulate_markov_chain,
    measure_global_switches
)


# Default parameters
DEFAULT_PARAMS = {
    'r': 0.045,      # Perception range
    'P': 0.015,      # Spontaneous flip probability
    'speed': 0.001,  # Movement speed
    'C': 1.0,        # Ring circumference
    'seed': 42       # Random seed
}


def task_7_1a():
    """
    Task 7.1a: Implement basic swarm dynamics and plot L_t vs t for one run.
    """
    print("=" * 60)
    print("Task 7.1a: Basic Swarm Dynamics")
    print("=" * 60)
    
    N = 20
    T = 500
    params = DEFAULT_PARAMS.copy()
    
    # Run simulation
    print(f"Running simulation with N={N}, T={T}...")
    swarm = LocustSwarm(N=N, r=params['r'], P=params['P'], 
                       speed=params['speed'], C=params['C'], 
                       seed=params['seed'])
    L_history = swarm.simulate(T)
    
    # Plot L_t vs t
    plt.figure(figsize=(10, 6))
    plt.plot(range(T), L_history, 'b-', linewidth=1.5)
    plt.xlabel('Time Step t', fontsize=12)
    plt.ylabel('Number of Left-Going Locusts $L_t$', fontsize=12)
    plt.title(f'Task 7.1a: Number of Left-Going Locusts vs Time (N={N})', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, N)
    plt.tight_layout()
    
    # Save plot
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/task7_1a_Lt_vs_t.png', dpi=150)
    print("Plot saved to results/task7_1a_Lt_vs_t.png")
    plt.close()
    
    print(f"Final L_t: {L_history[-1]}")
    print("Task 7.1a completed!\n")


def task_7_1b():
    """
    Task 7.1b: Build transition histogram A[L_t, L_{t+1}]
    """
    print("=" * 60)
    print("Task 7.1b: Transition Histogram")
    print("=" * 60)
    
    N = 20
    n_runs = 1000
    T = 500
    params = DEFAULT_PARAMS.copy()
    
    print(f"Running {n_runs} simulations with N={N}, T={T} each...")
    print("This may take a while...")
    
    # Gather transitions
    A, M = gather_transitions(N, n_runs, T, params)
    
    # Plot heatmap
    plt.figure(figsize=(10, 8))
    # Use log scale for better visualization
    A_log = np.log10(A + 1)  # Add 1 to avoid log(0)
    
    im = plt.imshow(A_log, cmap='hot', origin='lower', aspect='auto', interpolation='nearest')
    plt.colorbar(im, label='log10(Count + 1)')
    plt.xlabel('$L_{t+1}$', fontsize=14)
    plt.ylabel('$L_t$', fontsize=14)
    plt.title(f'Task 7.1b: Transition Histogram A[$L_t$, $L_{{t+1}}$] (N={N}, {n_runs} runs)', fontsize=14)
    plt.xticks(range(0, N + 1, 2))
    plt.yticks(range(0, N + 1, 2))
    plt.tight_layout()
    
    # Save plot
    plt.savefig('results/task7_1b_transition_histogram.png', dpi=150)
    print("Plot saved to results/task7_1b_transition_histogram.png")
    plt.close()
    
    # Print some statistics
    print(f"Total transitions recorded: {np.sum(A)}")
    print(f"Most common transition: {np.unravel_index(np.argmax(A), A.shape)}")
    print("Task 7.1b completed!\n")


def task_7_1c():
    """
    Task 7.1c: Compute transition probabilities and simulate reduced Markov model.
    """
    print("=" * 60)
    print("Task 7.1c: Reduced Markov Model")
    print("=" * 60)
    
    N = 20
    n_runs = 1000
    T = 500
    params = DEFAULT_PARAMS.copy()
    
    print(f"Gathering transitions from {n_runs} runs...")
    A, M = gather_transitions(N, n_runs, T, params)
    
    print("Computing transition probabilities...")
    P = compute_transition_probabilities(A, M)
    
    # Simulate full model for comparison
    print("Simulating full model...")
    swarm_full = LocustSwarm(N=N, r=params['r'], P=params['P'],
                            speed=params['speed'], C=params['C'],
                            seed=params['seed'] + 10000)
    L_full = swarm_full.simulate(T)
    
    # Simulate Markov chain
    print("Simulating reduced Markov chain...")
    L_markov = simulate_markov_chain(P, T, L0=N//2, seed=params['seed'] + 20000)
    
    # Plot comparison
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Full model
    axes[0].plot(range(T), L_full, 'b-', linewidth=1.5, alpha=0.7, label='Full Model')
    axes[0].set_xlabel('Time Step t', fontsize=12)
    axes[0].set_ylabel('$L_t$', fontsize=12)
    axes[0].set_title('Full Swarm Model', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(0, N)
    axes[0].legend()
    
    # Reduced Markov model
    axes[1].plot(range(T + 1), L_markov, 'r-', linewidth=1.5, alpha=0.7, label='Reduced Markov Model')
    axes[1].set_xlabel('Time Step t', fontsize=12)
    axes[1].set_ylabel('$L_t$', fontsize=12)
    axes[1].set_title('Reduced 1D Markov Chain Model', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, N)
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig('results/task7_1c_markov_comparison.png', dpi=150)
    print("Plot saved to results/task7_1c_markov_comparison.png")
    plt.close()
    
    # Qualitative comparison
    print("\nQualitative Comparison:")
    print(f"Full model - Mean L_t: {np.mean(L_full):.2f}, Std: {np.std(L_full):.2f}")
    print(f"Full model - Min: {np.min(L_full)}, Max: {np.max(L_full)}")
    print(f"Markov model - Mean L_t: {np.mean(L_markov):.2f}, Std: {np.std(L_markov):.2f}")
    print(f"Markov model - Min: {np.min(L_markov)}, Max: {np.max(L_markov)}")
    
    # Count switches (crossing N/2)
    full_switches = sum(1 for i in range(1, len(L_full)) 
                        if (L_full[i-1] < N/2 and L_full[i] >= N/2) or 
                           (L_full[i-1] >= N/2 and L_full[i] < N/2))
    markov_switches = sum(1 for i in range(1, len(L_markov))
                          if (L_markov[i-1] < N/2 and L_markov[i] >= N/2) or
                             (L_markov[i-1] >= N/2 and L_markov[i] < N/2))
    
    print(f"Full model - Number of switches across N/2: {full_switches}")
    print(f"Markov model - Number of switches across N/2: {markov_switches}")
    
    print("Task 7.1c completed!\n")


def task_7_2():
    """
    Task 7.2: Measure global switching behavior for variable swarm sizes.
    """
    print("=" * 60)
    print("Task 7.2: Global Switching Measurement")
    print("=" * 60)
    
    # Swarm sizes to test
    N_values = list(range(20, 151, 10))  # 20, 30, 40, ..., 150
    n_runs = 20
    T = 5000
    params = DEFAULT_PARAMS.copy()
    
    print(f"Testing swarm sizes: {N_values}")
    print(f"Running {n_runs} simulations per size, {T} steps each...")
    print("This will take a while...\n")
    
    avg_switch_times = []
    num_switches_list = []
    
    for N in N_values:
        print(f"Processing N={N}...", end=' ', flush=True)
        switch_durations = measure_global_switches(N, params, n_runs=n_runs, T=T)
        
        if len(switch_durations) > 0:
            avg_switch_time = np.mean(switch_durations)
            num_switches = len(switch_durations)
        else:
            avg_switch_time = np.nan
            num_switches = 0
        
        avg_switch_times.append(avg_switch_time)
        num_switches_list.append(num_switches)
        print(f"Avg switch time: {avg_switch_time:.2f}, Switches: {num_switches}")
    
    # Plot results
    fig, axes = plt.subplots(2, 1, figsize=(10, 10))
    
    # Average switch time vs N
    axes[0].plot(N_values, avg_switch_times, 'bo-', linewidth=2, markersize=8)
    axes[0].set_xlabel('Swarm Size N', fontsize=12)
    axes[0].set_ylabel('Average Switch Time', fontsize=12)
    axes[0].set_title('Task 7.2: Average Global Switch Time vs Swarm Size', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(min(N_values) - 5, max(N_values) + 5)
    
    # Number of switches vs N
    axes[1].plot(N_values, num_switches_list, 'ro-', linewidth=2, markersize=8)
    axes[1].set_xlabel('Swarm Size N', fontsize=12)
    axes[1].set_ylabel('Number of Observed Switches', fontsize=12)
    axes[1].set_title('Task 7.2: Number of Global Switches vs Swarm Size', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(min(N_values) - 5, max(N_values) + 5)
    
    plt.tight_layout()
    plt.savefig('results/task7_2_global_switching.png', dpi=150)
    print("\nPlot saved to results/task7_2_global_switching.png")
    plt.close()
    
    # Print summary
    print("\nSummary:")
    print(f"{'N':<6} {'Avg Switch Time':<18} {'Num Switches':<15}")
    print("-" * 40)
    for N, avg_time, num_sw in zip(N_values, avg_switch_times, num_switches_list):
        if not np.isnan(avg_time):
            print(f"{N:<6} {avg_time:<18.2f} {num_sw:<15}")
        else:
            print(f"{N:<6} {'No switches':<18} {num_sw:<15}")
    
    print("\nTask 7.2 completed!\n")


def main():
    """Run all tasks."""
    print("\n" + "=" * 60)
    print("LOCUST SWARM SIMULATION - TASK 7")
    print("=" * 60 + "\n")
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    # Run all tasks
    try:
        task_7_1a()
        task_7_1b()
        task_7_1c()
        task_7_2()
        
        print("=" * 60)
        print("ALL TASKS COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nResults saved in the 'results/' directory:")
        print("  - task7_1a_Lt_vs_t.png")
        print("  - task7_1b_transition_histogram.png")
        print("  - task7_1c_markov_comparison.png")
        print("  - task7_2_global_switching.png")
        
    except Exception as e:
        print(f"\nError occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
