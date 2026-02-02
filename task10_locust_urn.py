import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

from locust_swarm import LocustSwarm


# Fixed Task 10 parameters
TASK10_PARAMS = {
    "C": 0.5,       # Ring circumference
    "N": 50,        # Swarm size
    "speed": 0.01,  # Movement speed
    "r": 0.045,     # Perception range
    "P": 0.15,      # Spontaneous switch probability
    "seed": 42,     # Base seed
}


def collect_deltaL_data(
    n_runs: int = 50000,
    T_stabilize: int = 100,
    T_record: int = 20,
) -> pd.DataFrame:
    """Collect empirical ΔL(L) data for Task 10.1."""
    N = TASK10_PARAMS["N"]
    delta_sum = np.zeros(N + 1, dtype=float)
    count = np.zeros(N + 1, dtype=int)

    for run in range(n_runs):
        seed = TASK10_PARAMS["seed"] + run
        swarm = LocustSwarm(
            N=N,
            r=TASK10_PARAMS["r"],
            P=TASK10_PARAMS["P"],
            speed=TASK10_PARAMS["speed"],
            C=TASK10_PARAMS["C"],
            seed=seed,
        )

        # Stabilization period
        for _ in range(T_stabilize):
            swarm.step()

        L_prev = swarm.get_L()
        for _ in range(T_record):
            swarm.step()
            L_curr = swarm.get_L()
            dL = L_curr - L_prev
            delta_sum[L_prev] += dL
            count[L_prev] += 1
            L_prev = L_curr

    with np.errstate(divide="ignore", invalid="ignore"):
        delta_avg = np.zeros_like(delta_sum)
        mask = count > 0
        delta_avg[mask] = delta_sum[mask] / count[mask]

    data = pd.DataFrame(
        {
            "L": np.arange(N + 1),
            "delta_sum": delta_sum,
            "count": count,
            "delta_avg": delta_avg,
        }
    )
    return data


def urn_model_delta_s(s: np.ndarray, c: float, phi: float) -> np.ndarray:
    """Urn model Δs(s) according to Equation (3)."""
    return 4.0 * c * (phi * np.sin(np.pi * s) - 0.5) * (s - 0.5)


def fit_urn_model(data: pd.DataFrame):
    """Fit urn model to empirical ΔL(L) data."""
    N = TASK10_PARAMS["N"]

    mask = data["count"] > 0
    L_vals = data.loc[mask, "L"].to_numpy(dtype=float)
    deltaL = data.loc[mask, "delta_avg"].to_numpy(dtype=float)

    s_vals = L_vals / N
    delta_s = deltaL / N

    p0 = [1.0, 0.5]
    bounds = ([0.0, 0.0], [np.inf, 1.0])

    popt, pcov = curve_fit(
        urn_model_delta_s,
        s_vals,
        delta_s,
        p0=p0,
        bounds=bounds,
        maxfev=10000,
    )

    c_fit, phi_fit = popt
    return c_fit, phi_fit, pcov


def plot_results(data: pd.DataFrame, c_fit: float, phi_fit: float):
    """Create Task 10.1 plots and save them to results/."""
    os.makedirs("results", exist_ok=True)
    N = TASK10_PARAMS["N"]

    # Scatter of empirical ΔL(L) and fitted curve
    mask = data["count"] > 0
    L_vals = data.loc[mask, "L"].to_numpy(dtype=float)
    deltaL = data.loc[mask, "delta_avg"].to_numpy(dtype=float)
    s_vals = L_vals / N

    s_grid = np.linspace(0.0, 1.0, 500)
    delta_s_fit = urn_model_delta_s(s_grid, c_fit, phi_fit)
    deltaL_fit = N * delta_s_fit

    plt.figure(figsize=(8, 6))
    plt.scatter(L_vals, deltaL, color="tab:blue", label="Empirical ΔL(L)", alpha=0.7)
    plt.plot(N * s_grid, deltaL_fit, color="tab:red", label="Fitted urn model", linewidth=2)
    plt.axhline(0.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Number of left-goers L")
    plt.ylabel("Average change ΔL")
    plt.title("Task 10.1: Empirical ΔL(L) and fitted urn model")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/task10_deltaL_fit.png", dpi=150)
    plt.close()

    # Probability of positive feedback P_FB(s)
    s_grid = np.linspace(0.0, 1.0, 500)
    P_FB = phi_fit * np.sin(np.pi * s_grid)

    plt.figure(figsize=(8, 6))
    plt.plot(s_grid, P_FB, color="tab:green", linewidth=2)
    plt.xlabel("Fraction of left-goers s = L / N")
    plt.ylabel("Positive feedback probability $P_{FB}(s)$")
    plt.title("Task 10.1: Fitted positive feedback probability")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/task10_PFB.png", dpi=150)
    plt.close()


def save_summary(data: pd.DataFrame, c_fit: float, phi_fit: float, pcov):
    """Save numerical summary of fit and fixed points."""
    os.makedirs("results", exist_ok=True)
    N = TASK10_PARAMS["N"]

    mask = data["count"] > 0
    L_vals = data.loc[mask, "L"].to_numpy(dtype=float)
    deltaL = data.loc[mask, "delta_avg"].to_numpy(dtype=float)

    # Fixed points as approximate zeros of ΔL(L)
    fixed_points = []
    for i in range(1, len(L_vals)):
        if deltaL[i - 1] == 0.0:
            fixed_points.append(L_vals[i - 1])
        elif deltaL[i - 1] * deltaL[i] < 0.0:
            L_zero = L_vals[i - 1] + (0.0 - deltaL[i - 1]) * (L_vals[i] - L_vals[i - 1]) / (
                deltaL[i] - deltaL[i - 1]
            )
            fixed_points.append(L_zero)

    summary_lines = []
    summary_lines.append("Task 10.1 urn model fit")
    summary_lines.append(f"N = {N}, C = {TASK10_PARAMS['C']}, r = {TASK10_PARAMS['r']}, P = {TASK10_PARAMS['P']}")
    summary_lines.append(f"Speed = {TASK10_PARAMS['speed']}")
    summary_lines.append("")
    summary_lines.append(f"Fitted scaling constant c = {c_fit:.4f}")
    summary_lines.append(f"Fitted feedback intensity phi = {phi_fit:.4f}")
    summary_lines.append("")
    summary_lines.append("Approximate fixed points L* with ΔL(L*) ≈ 0:")
    if fixed_points:
        for L_star in fixed_points:
            s_star = L_star / N
            summary_lines.append(f"  L* ≈ {L_star:.2f}  (s* ≈ {s_star:.3f})")
    else:
        summary_lines.append("  None detected within sampled range.")

    with open("results/task10_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))


def main():
    """Run full Task 10.1 pipeline."""
    print("=" * 60)
    print("Task 10.1: Urn model for locust scenario")
    print("=" * 60)

    os.makedirs("results", exist_ok=True)

    print("Collecting ΔL(L) data ...")
    data = collect_deltaL_data()
    csv_path = "results/task10_deltaL_data.csv"
    data.to_csv(csv_path, index=False)
    print(f"Saved empirical data to {csv_path}")

    print("Fitting urn model ...")
    c_fit, phi_fit, pcov = fit_urn_model(data)
    print(f"Fitted parameters: c = {c_fit:.4f}, phi = {phi_fit:.4f}")

    print("Generating plots ...")
    plot_results(data, c_fit, phi_fit)

    print("Saving numerical summary ...")
    save_summary(data, c_fit, phi_fit, pcov)

    print("Done. All Task 10.1 outputs are in the 'results/' directory.")


if __name__ == "__main__":
    main()

