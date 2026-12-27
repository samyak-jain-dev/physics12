import matplotlib
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "#fafbfd",
})

"""Lab 4: Euler Method: Numerical vs Analytical Solution and Convergence Analysis.
Solves dy/dt = -k*y using Explicit Euler and RK4 across step sizes, verifying O(dt)
global convergence for Euler vs O(dt^4) for RK4.
"""
import json, os

def euler_decay(y0, k, dt, T):
    n = int(round(T / dt))
    t = np.linspace(0, T, n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        y[i + 1] = y[i] + (-k * y[i]) * dt
    return t, y

def rk4_decay(y0, k, dt, T):
    n = int(round(T / dt))
    t = np.linspace(0, T, n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        k1 = -k * y[i]
        k2 = -k * (y[i] + 0.5 * dt * k1)
        k3 = -k * (y[i] + 0.5 * dt * k2)
        k4 = -k * (y[i] + dt * k3)
        y[i + 1] = y[i] + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y

def run_lab(plot_dir="plots", show=True):
    os.makedirs(plot_dir, exist_ok=True)
    y0 = 100.0
    k = 0.5
    T = 5.0
    y_exact_T = y0 * np.exp(-k * T)

    t_fine = np.linspace(0, T, 500)
    y_exact = y0 * np.exp(-k * t_fine)

    dt_plot = [1.0, 0.5, 0.25, 0.05]
    cols = ["#dc2626", "#d97706", "#0f766e", "#1d4ed8"]

    dt_conv = np.array([1.0, 0.5, 0.25, 0.1, 0.05, 0.025, 0.01])
    err_euler = np.array([abs(euler_decay(y0, k, dt, T)[1][-1] - y_exact_T) for dt in dt_conv])
    err_rk4 = np.array([abs(rk4_decay(y0, k, dt, T)[1][-1] - y_exact_T) for dt in dt_conv])

    slope_euler = float(np.polyfit(np.log10(dt_conv[2:]), np.log10(err_euler[2:]), 1)[0])
    slope_rk4 = float(np.polyfit(np.log10(dt_conv[2:]), np.log10(err_rk4[2:]), 1)[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)

    # Panel 1: Numerical vs Analytical Solutions
    ax1.plot(t_fine, y_exact, "k-", lw=2.2, label="Analytical $100 e^{-0.5t}$")
    for dt, col in zip(dt_plot, cols):
        t_e, y_e = euler_decay(y0, k, dt, T)
        ax1.plot(t_e, y_e, "o--", ms=3.5 if dt >= 0.25 else 1.5, lw=1.3, color=col, label=f"Euler $\\Delta t = {dt}$ s")
    ax1.set_title("A. Explicit Euler vs. Analytical Decay")
    ax1.set_xlabel("Time $t$ (s)")
    ax1.set_ylabel("State $y(t)$")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.0)

    # Panel 2: Log-Log Convergence Analysis
    ax2.loglog(dt_conv, err_euler, "o-", lw=1.8, ms=5, color="#dc2626", label=f"Euler (Slope = {slope_euler:.2f} $\\approx O(\\Delta t)$)")
    ax2.loglog(dt_conv, err_rk4, "s-", lw=1.8, ms=5, color="#1d4ed8", label=f"RK4 (Slope = {slope_rk4:.2f} $\\approx O(\\Delta t^4)$)")
    ax2.set_title("B. Global Error Convergence at $T = 5.0$ s")
    ax2.set_xlabel("Step Size $\\Delta t$ (s)")
    ax2.set_ylabel("Global Error $|y_{num}(T) - y_{exact}(T)|$")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)

    out_path = os.path.join(plot_dir, "lab_04_output.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if show and os.environ.get('HEADLESS') != '1':
        plt.show()
    else:
        plt.close(fig)

    results = {
        "lab": 4,
        "title": "Euler Method: Numerical vs Analytical Solution and Convergence Analysis",
        "exact_y_T5": round(float(y_exact_T), 4),
        "euler_err_dt_1_0": round(float(err_euler[0]), 4),
        "euler_err_dt_0_1": round(float(err_euler[3]), 4),
        "euler_err_dt_0_01": round(float(err_euler[-1]), 5),
        "rk4_err_dt_0_01": f"{err_rk4[-1]:.2e}",
        "euler_convergence_slope": round(slope_euler, 3),
        "rk4_convergence_slope": round(slope_rk4, 3),
        "plot": out_path,
    }
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    run_lab(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"))
