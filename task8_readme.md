## Task 8 – Rate Equations (Searching, Avoiding, Homing)

This repository contains an implementation of Task 8 from the course *Collective Robotics and Scalability* based on the assignment description in `docs/CRS8.pdf`.

- **Part A**: Simulation of the original rate-equation model with delay for searching/avoiding robots and puck density.
- **Part B**: Extended model including a homing state with additional delay and a scenario with a reset of the puck ratio at \(t = 80\).

All new code for this task is in `task8_rates.py`, and all results are stored in the `results/` directory.

---

### 1. Environment Setup

- **Python version**: 3.9+ recommended
- **Required packages** (already listed in `requirements.txt`):
  - `numpy`
  - `matplotlib`

Install dependencies (from the root of the repo):

```bash
pip install -r requirements.txt
```

---

### 2. Running the Simulations

From the root of the repository:

```bash
python3 task8_rates.py
```

This script will:

- Run **Part A**: simulate the delay equations for
  - \(\alpha_r = 0.6\), \(\alpha_p = 0.2\), \(\tau_a = 2\)
  - Initial conditions: \(n_s(0) = 1\), \(m(0) = 1\)
  - Time horizon: \(t \in (0, 50]\) with step size \(\Delta t = 10^{-4}\)
- Run **Part B** twice:
  - Scenario 1: Extended model with homing state \(n_h\) and delay \(\tau_h = 15\), time horizon \(t \in (0, 160]\)
  - Scenario 2: Same as Scenario 1, but with a manual reset \(m(80) = 0.5\) during the integration

The script uses forward Euler integration and stores the full time series in NumPy `.npz` files.

---

### 3. Output Files

After running `python3 task8_rates.py`, the following files are created in `results/`:

- **Part A**
  - `task8_part_a_data.npz` – arrays `t`, `n_s`, and `m`
  - `task8_part_a_ns_m.png` – plot of \(n_s(t)\) and \(m(t)\) on \([0, 50]\)

- **Part B – baseline (no reset)**
  - `task8_part_b_data.npz` – arrays `t`, `n_s`, `n_h`, and `m`
  - `task8_part_b_ns_nh_m.png` – plot of \(n_s(t)\), \(n_h(t)\), and \(m(t)\) on \([0, 160]\)

- **Part B – reset at \(t = 80\)**
  - `task8_part_b_data_reset.npz` – arrays `t`, `n_s`, `n_h`, and `m` with reset applied
  - `task8_part_b_ns_nh_m_reset.png` – plot of \(n_s(t)\), \(n_h(t)\), and \(m(t)\) on \([0, 160]\) with puck reset

You can load the `.npz` files in Python to perform additional analysis, e.g.:

```python
import numpy as np

data = np.load("results/task8_part_b_data.npz")
t = data["t"]
n_s = data["n_s"]
n_h = data["n_h"]
m = data["m"]
```

---

### 4. Model Summary

- **Delay handling**:
  - The avoidance delay \(\tau_a\) is implemented via an index shift over stored values of \(n_s\).
  - For \(t < \tau_a\), the delayed term \(n_s(t - \tau_a)\) is set to \(0\) (history assumption consistent with the assignment description).
- **Part B homing dynamics**:
  - Robots that find pucks leave the searching state at rate \(\alpha_p n_s m\) and enter the homing state.
  - After a fixed homing delay \(\tau_h\), they deterministically return from homing to searching, implemented by re-using the rate \(\alpha_p n_s(t - \tau_h) m(t - \tau_h)\) from the past.
  - Homing robots do not participate in avoidance interactions, matching the problem statement.

