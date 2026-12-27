import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import json, os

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

"""Lab 9: Motion Generation.
Compares Cubic (C1) vs Quintic (C2, zero boundary acceleration) polynomial
trajectories and generates a smooth 2D multi-waypoint clamped cubic spline path
using pure NumPy linear algebra.
"""

def clamped_cubic_spline(t_nodes, y_nodes, t_eval, dy0=0.0, dyn=0.0):
    """Solves a C2 clamped cubic spline using NumPy."""
    n = len(t_nodes) - 1
    h = np.diff(t_nodes)
    A = np.zeros((n + 1, n + 1), dtype=float)
    b = np.zeros(n + 1, dtype=float)

    A[0, 0] = 2.0 * h[0]
    A[0, 1] = h[0]
    b[0] = 3.0 * ((y_nodes[1] - y_nodes[0]) / h[0] - dy0)

    for i in range(1, n):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2.0 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
        b[i] = 3.0 * ((y_nodes[i + 1] - y_nodes[i]) / h[i] - (y_nodes[i] - y_nodes[i - 1]) / h[i - 1])

    A[n, n - 1] = h[n - 1]
    A[n, n] = 2.0 * h[n - 1]
    b[n] = 3.0 * (dyn - (y_nodes[n] - y_nodes[n - 1]) / h[n - 1])

    c = np.linalg.solve(A, b)
    a = y_nodes[:-1]
    d = (c[1:] - c[:-1]) / (3.0 * h)
    b_coef = (y_nodes[1:] - y_nodes[:-1]) / h - h * (2.0 * c[:-1] + c[1:]) / 3.0

    y_out = np.zeros_like(t_eval)
    dy_out = np.zeros_like(t_eval)
    for idx, tq in enumerate(t_eval):
        seg = int(np.clip(np.searchsorted(t_nodes, tq, side="right") - 1, 0, n - 1))
        dt = tq - t_nodes[seg]
        y_out[idx] = a[seg] + b_coef[seg] * dt + c[seg] * dt**2 + d[seg] * dt**3
        dy_out[idx] = b_coef[seg] + 2.0 * c[seg] * dt + 3.0 * d[seg] * dt**2
    return y_out, dy_out

def run_lab(plot_dir="plots", show=True):
    os.makedirs(plot_dir, exist_ok=True)
    T = 2.0
    t = np.linspace(0, T, 300)
    tau = t / T
    q_cub = 3 * tau**2 - 2 * tau**3
    v_cub = (6 * tau - 6 * tau**2) / T
    a_cub = (6 - 12 * tau) / T**2

    q_qui = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    v_qui = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / T
    a_qui = (60 * tau - 180 * tau**2 + 120 * tau**3) / T**2

    t_wp = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    x_wp = np.array([0.0, 1.2, 2.5, 3.8, 5.0])
    y_wp = np.array([0.0, 1.5, 1.1, 2.4, 2.0])
    t_path = np.linspace(0.0, 4.0, 200)
    x_path, vx_path = clamped_cubic_spline(t_wp, x_wp, t_path)
    y_path, vy_path = clamped_cubic_spline(t_wp, y_wp, t_path)
    speed_path = np.hypot(vx_path, vy_path)
    path_length = float(np.sum(np.hypot(np.diff(x_path), np.diff(y_path))))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)

    ax1.plot(t, a_cub, "--", color="#dc2626", lw=1.8, label=rf"Cubic Accel (Jump $\pm{a_cub[0]:.1f}$)")
    ax1.plot(t, a_qui, color="#1d4ed8", lw=2.0, label="Quintic Accel (Zero at Ends)")
    ax1.plot(t, v_qui, ":", color="#0f766e", lw=1.8, label=f"Quintic Velocity (Peak {np.max(v_qui):.2f})")
    ax1.axhline(0.0, color="#64748b", lw=0.8)
    ax1.set_title("A. Cubic vs. Quintic Trajectory Kinematics")
    ax1.set_xlabel("Time $t$ (s)")
    ax1.set_ylabel("Velocity / Acceleration")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.6)

    ax2.plot(x_path, y_path, color="#1d4ed8", lw=2.2, label=f"Clamped Cubic Spline (L={path_length:.2f} m)")
    ax2.scatter(x_wp, y_wp, color="#dc2626", s=50, zorder=5, label="Prescribed Waypoints (5)")
    idx_q = np.linspace(15, len(t_path) - 15, 10, dtype=int)
    ax2.quiver(x_path[idx_q], y_path[idx_q], vx_path[idx_q], vy_path[idx_q],
               color="#0f766e", scale=12, width=0.007, label="Tangent Velocity")
    ax2.set_title("B. 2D Multi-Waypoint Motion Generation")
    ax2.set_xlabel("$x$ (m)")
    ax2.set_ylabel("$y$ (m)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.6)

    out_path = os.path.join(plot_dir, "lab_09_output.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if show and os.environ.get('HEADLESS') != '1':
        plt.show()
    else:
        plt.close(fig)

    results = {
        "lab": 9,
        "title": "Motion Generation",
        "cubic_peak_vel": round(float(np.max(v_cub)), 3),
        "cubic_end_accel": round(float(a_cub[0]), 3),
        "quintic_peak_vel": round(float(np.max(v_qui)), 3),
        "quintic_peak_accel": round(float(np.max(a_qui)), 3),
        "quintic_end_accel": round(float(a_qui[0]), 4),
        "spline_path_length_m": round(path_length, 3),
        "spline_max_speed_ms": round(float(np.max(speed_path)), 3),
        "plot": out_path,
    }
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    run_lab(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"))
