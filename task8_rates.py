import numpy as np
import matplotlib.pyplot as plt
import os


ALPHA_R = 0.6
ALPHA_P = 0.2
TAU_A = 2.0
TAU_H = 15.0
DT = 0.0001


def simulate_part_a(t_max: float = 50.0):
    n_steps = int(t_max / DT)
    t_values = np.linspace(0.0, t_max, n_steps + 1)

    n_s = np.zeros(n_steps + 1)
    m = np.zeros(n_steps + 1)

    n_s[0] = 1.0
    m[0] = 1.0

    delay_steps_a = int(TAU_A / DT)

    for k in range(n_steps):
        if k >= delay_steps_a:
            n_s_delay = n_s[k - delay_steps_a]
        else:
            n_s_delay = 0.0

        dn_s_dt = -ALPHA_R * n_s[k] * (n_s[k] + 1.0) + ALPHA_R * n_s_delay * (n_s_delay + 1.0)
        dm_dt = -ALPHA_P * n_s[k] * m[k]

        n_s[k + 1] = max(n_s[k] + DT * dn_s_dt, 0.0)
        m[k + 1] = max(m[k] + DT * dm_dt, 0.0)

    os.makedirs("results", exist_ok=True)
    np.savez("results/task8_part_a_data.npz", t=t_values, n_s=n_s, m=m)

    plt.figure(figsize=(8, 5))
    plt.plot(t_values, n_s, label=r"$n_s(t)$")
    plt.plot(t_values, m, label=r"$m(t)$")
    plt.xlabel("t")
    plt.ylabel("Value")
    plt.title("Task 8.1a: Rate equations with avoidance delay")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/task8_part_a_ns_m.png", dpi=150)
    plt.close()


def simulate_part_b(t_max: float = 160.0, reset_m_at_80: bool = False):
    n_steps = int(t_max / DT)
    t_values = np.linspace(0.0, t_max, n_steps + 1)

    n_s = np.zeros(n_steps + 1)
    n_h = np.zeros(n_steps + 1)
    m = np.zeros(n_steps + 1)

    n_s[0] = 1.0
    n_h[0] = 0.0
    m[0] = 1.0

    delay_steps_a = int(TAU_A / DT)
    delay_steps_h = int(TAU_H / DT)

    for k in range(n_steps):
        if k >= delay_steps_a:
            n_s_delay = n_s[k - delay_steps_a]
        else:
            n_s_delay = 0.0

        if k >= delay_steps_h:
            ns_past = n_s[k - delay_steps_h]
            m_past = m[k - delay_steps_h]
            homing_return = ALPHA_P * ns_past * m_past
        else:
            homing_return = 0.0

        pickup_rate = ALPHA_P * n_s[k] * m[k]

        dn_s_dt = -ALPHA_R * n_s[k] * (n_s[k] + 1.0) + ALPHA_R * n_s_delay * (n_s_delay + 1.0)
        dn_s_dt -= pickup_rate
        dn_s_dt += homing_return

        dn_h_dt = pickup_rate - homing_return

        dm_dt = -pickup_rate

        n_s[k + 1] = max(n_s[k] + DT * dn_s_dt, 0.0)
        n_h[k + 1] = max(n_h[k] + DT * dn_h_dt, 0.0)
        m[k + 1] = max(m[k] + DT * dm_dt, 0.0)

        if reset_m_at_80:
            if t_values[k] < 80.0 <= t_values[k + 1]:
                m[k + 1] = 0.5

    os.makedirs("results", exist_ok=True)
    suffix = "_reset" if reset_m_at_80 else ""
    np.savez(f"results/task8_part_b_data{suffix}.npz", t=t_values, n_s=n_s, n_h=n_h, m=m)

    plt.figure(figsize=(8, 5))
    plt.plot(t_values, n_s, label=r"$n_s(t)$")
    plt.plot(t_values, n_h, label=r"$n_h(t)$")
    plt.plot(t_values, m, label=r"$m(t)$")
    plt.xlabel("t")
    plt.ylabel("Value")
    title = "Task 8.1b: Extended model with homing"
    if reset_m_at_80:
        title += " (with reset at t=80)"
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"results/task8_part_b_ns_nh_m{suffix}.png", dpi=150)
    plt.close()


def main():
    print("=" * 60)
    print("RATE EQUATION SIMULATIONS - TASK 8")
    print("=" * 60)

    os.makedirs("results", exist_ok=True)

    print("Running Part A (initial model)...")
    simulate_part_a()
    print("Part A finished, results in results/task8_part_a_*.png/.npz")

    print("Running Part B (extended model, baseline)...")
    simulate_part_b(reset_m_at_80=False)
    print("Baseline Part B finished, results in results/task8_part_b_*.png/.npz")

    print("Running Part B (extended model, reset m(80)=0.5)...")
    simulate_part_b(reset_m_at_80=True)
    print("Reset scenario finished, results in results/task8_part_b_*_reset.png/.npz")


if __name__ == "__main__":
    main()

