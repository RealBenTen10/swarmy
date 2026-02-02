import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os


def load_results():
    """Load experiment results."""
    results_file = 'results/task9_foraging_results.csv'
    summary_file = 'results/task9_foraging_summary.csv'
    
    if not os.path.exists(results_file):
        print(f"Error: Results file {results_file} not found.")
        print("Please run task9_foraging_experiment.py first.")
        return None, None
    
    results_df = pd.read_csv(results_file)
    summary_df = pd.read_csv(summary_file) if os.path.exists(summary_file) else None
    
    return results_df, summary_df


def plot_performance_vs_swarm_size(results_df, summary_df=None):
    """
    Plot swarm performance (y-axis) vs swarm size (x-axis).
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot individual runs as scatter points
    swarm_sizes = sorted(results_df['swarm_size'].unique())
    
    for size in swarm_sizes:
        size_data = results_df[results_df['swarm_size'] == size]['performance']
        x_pos = [size] * len(size_data)
        ax.scatter(x_pos, size_data, alpha=0.5, s=50, color='lightblue', edgecolors='blue')
    
    # Plot mean performance with error bars
    if summary_df is not None:
        ax.errorbar(
            summary_df['swarm_size'],
            summary_df['mean_performance'],
            yerr=summary_df['std_performance'],
            fmt='o-',
            linewidth=2,
            markersize=8,
            capsize=5,
            capthick=2,
            label='Mean Performance ± Std Dev',
            color='red'
        )
    else:
        # Calculate mean and std if summary not available
        summary = results_df.groupby('swarm_size')['performance'].agg(['mean', 'std']).reset_index()
        ax.errorbar(
            summary['swarm_size'],
            summary['mean'],
            yerr=summary['std'],
            fmt='o-',
            linewidth=2,
            markersize=8,
            capsize=5,
            capthick=2,
            label='Mean Performance ± Std Dev',
            color='red'
        )
    
    ax.set_xlabel('Swarm Size (N)', fontsize=12)
    ax.set_ylabel('Swarm Performance (Objects Delivered)', fontsize=12)
    ax.set_title('Task 9: Swarm Performance vs Swarm Size\n(Foraging Task)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    # Set x-axis to show all swarm sizes
    ax.set_xticks(swarm_sizes)
    
    plt.tight_layout()
    
    # Save plot
    output_file = 'results/task9_performance_vs_swarm_size.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {output_file}")
    
    plt.show()
    
    return fig


def fit_1d_model(swarm_sizes, performances):
    """
    Fit a simple 1-D model to the data.
    Try different models: linear, quadratic, exponential saturation.
    """
    try:
        from scipy.optimize import curve_fit
    except ImportError:
        print("Warning: scipy not available. Using simple linear fit.")
        # Simple linear fit without scipy
        n = len(swarm_sizes)
        sum_x = sum(swarm_sizes)
        sum_y = sum(performances)
        sum_xy = sum(x * y for x, y in zip(swarm_sizes, performances))
        sum_x2 = sum(x * x for x in swarm_sizes)
        
        a = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x) if (n * sum_x2 - sum_x * sum_x) != 0 else 0
        b = (sum_y - a * sum_x) / n if n > 0 else 0
        
        def linear_model(x, a_param=a, b_param=b):  # pyright: ignore[reportRedeclaration]
            return a_param * x + b_param
        
        return linear_model, 'Linear', [a, b], 0.0
    
    # Model 1: Linear (y = a*x + b)
    def linear_model(x, a, b):
        return a * x + b
    
    # Model 2: Quadratic (y = a*x^2 + b*x + c)
    def quadratic_model(x, a, b, c):
        return a * x**2 + b * x + c
    
    # Model 3: Exponential saturation (y = a*(1 - exp(-b*x)))
    def exp_saturation_model(x, a, b):
        return a * (1 - np.exp(-b * x))
    
    # Model 4: Power law with saturation (y = a*x^b / (c + x^b))
    def power_saturation_model(x, a, b, c):
        return a * (x**b) / (c + x**b)
    
    models = {
        'Linear': linear_model,
        'Quadratic': quadratic_model,
        'Exponential Saturation': exp_saturation_model,
        'Power Saturation': power_saturation_model
    }
    
    best_model = None
    best_name = None
    best_params = None
    best_r2 = -np.inf
    
    for name, model_func in models.items():
        try:
            if name == 'Linear':
                popt, _ = curve_fit(model_func, swarm_sizes, performances, p0=[1, 0])
            elif name == 'Quadratic':
                popt, _ = curve_fit(model_func, swarm_sizes, performances, p0=[-0.1, 2, 0])
            elif name == 'Exponential Saturation':
                popt, _ = curve_fit(model_func, swarm_sizes, performances, p0=[50, 0.1], maxfev=10000)
            elif name == 'Power Saturation':
                popt, _ = curve_fit(model_func, swarm_sizes, performances, p0=[50, 1, 10], maxfev=10000)
            
            # Calculate R²
            y_pred = model_func(swarm_sizes, *popt)  # pyright: ignore[reportPossiblyUnboundVariable]
            ss_res = np.sum((performances - y_pred)**2)
            ss_tot = np.sum((performances - np.mean(performances))**2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            
            if r2 > best_r2:
                best_r2 = r2
                best_model = model_func
                best_name = name
                best_params = popt  # pyright: ignore[reportPossiblyUnboundVariable]
        except Exception as e:
            # Skip models that fail to fit
            continue
    
    return best_model, best_name, best_params, best_r2


def plot_with_model(results_df, summary_df=None):
    """
    Plot performance vs swarm size with fitted 1-D model.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Get data
    if summary_df is not None:
        swarm_sizes = summary_df['swarm_size'].values
        performances = summary_df['mean_performance'].values
    else:
        summary = results_df.groupby('swarm_size')['performance'].agg(['mean', 'std']).reset_index()
        swarm_sizes = summary['swarm_size'].values
        performances = summary['mean'].values
    
    # Plot data points
    ax.scatter(swarm_sizes, performances, s=100, color='blue', zorder=3, label='Observed Performance')
    
    # Fit 1-D model
    model_func, model_name, params, r2 = fit_1d_model(swarm_sizes, performances)
    
    if model_func is not None:
        # Plot fitted model
        x_model = np.linspace(min(swarm_sizes), max(swarm_sizes), 100)
        y_model = model_func(x_model, *params)  # pyright: ignore[reportOptionalIterable]
        ax.plot(x_model, y_model, 'r--', linewidth=2, 
                label=f'Fitted Model ({model_name})\nR² = {r2:.3f}')
        
        print(f"\nBest Model: {model_name}")
        print(f"R² = {r2:.3f}")
        print(f"Parameters: {params}")
    
    ax.set_xlabel('Swarm Size (N)', fontsize=12)
    ax.set_ylabel('Swarm Performance (Objects Delivered)', fontsize=12)
    ax.set_title('Task 9: Swarm Performance vs Swarm Size\n(1-D Model Validation)', 
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    
    # Save plot
    output_file = 'results/task9_performance_with_model.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Plot with model saved to {output_file}")
    
    plt.show()
    
    return fig


def main():
    """Main function."""
    print("Loading results...")
    results_df, summary_df = load_results()
    
    if results_df is None:
        return
    
    print("\nCreating visualizations...")
    
    # Plot 1: Performance vs Swarm Size
    plot_performance_vs_swarm_size(results_df, summary_df)
    
    # Plot 2: Performance with fitted 1-D model
    plot_with_model(results_df, summary_df)
    
    print("\nVisualization complete!")


if __name__ == "__main__":
    main()
