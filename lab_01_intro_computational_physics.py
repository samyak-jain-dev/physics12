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

"""Lab 1: Introduction to Computational Physics.
Free-fall with quadratic air drag (numerical vs analytical) and finite-difference
truncation vs floating-point round-off error analysis.
"""
import json, os

def run_lab(plot_dir="plots", show=True):
    os.makedirs(plot_dir, exist_ok=True)
    # Part A: Free-fall with and without quadratic air drag
    g = 9.81          # m/s^2
    m = 0.5           # kg
    c_d = 0.02        # kg/m (0.5 * rho * Cd * A)
    v_term = np.sqrt(m * g / c_d)
    dt = 0.01
    t = np.arange(0, 6.0 + dt, dt)

    # Analytical vacuum solution
    v_vac = g * t
    y_vac = np.maximum(0.0, 150.0 - 0.5 * g * t**2)

    # Exact analytical drag solution: v(t) = v_t * tanh(g*t / v_t)
    v_drag_exact = v_term * np.tanh(g * t / v_term)

    # Numerical time-stepping (Euler) for quadratic drag
    v_drag = np.zeros_like(t)
    y_drag = np.zeros_like(t)
    y_drag[0] = 150.0
    for i in range(len(t) - 1):
        a = g - (c_d / m) * v_drag[i]**2
        v_drag[i + 1] = v_drag[i] + a * dt
        y_drag[i + 1] = max(0.0, y_drag[i] - v_drag[i] * dt)

    # Part B: Truncation vs Round-off Error in Numerical Differentiation of sin(x) at x = 1.0
    x0 = 1.0
    exact_deriv = np.cos(x0)
    h_vals = np.logspace(-15, -1, 60)
    fwd_err = np.abs((np.sin(x0 + h_vals) - np.sin(x0)) / h_vals - exact_deriv)
    cen_err = np.abs((np.sin(x0 + h_vals) - np.sin(x0 - h_vals)) / (2 * h_vals) - exact_deriv)

    h_opt_fwd = h_vals[np.argmin(fwd_err)]
    min_err_fwd = np.min(fwd_err)
    h_opt_cen = h_vals[np.argmin(cen_err)]
    min_err_cen = np.min(cen_err)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)

    # Panel 1: Velocity vs Time
    ax1.plot(t, v_vac, "--", color="#64748b", lw=1.8, label="Vacuum (Analytical: $v = gt$)")
    ax1.plot(t, v_drag, color="#1d4ed8", lw=2.0, label="Quadratic Drag (Numerical)")
    ax1.axhline(v_term, color="#dc2626", ls=":", lw=1.4, label=f"Terminal Velocity ({v_term:.2f} m/s)")
    ax1.set_title("A. Free-Fall Velocity: Vacuum vs. Air Drag")
    ax1.set_xlabel("Time $t$ (s)")
    ax1.set_ylabel("Downward Speed $v(t)$ (m/s)")
    ax1.set_ylim(0, 35)
    ax1.legend(loc="lower right", frameon=True, facecolor="white")

    # Panel 2: Truncation vs Round-off Error
    ax2.loglog(h_vals, fwd_err, "o-", ms=3, lw=1.4, color="#d97706", label="Forward Diff $O(h)$")
    ax2.loglog(h_vals, cen_err, "s-", ms=3, lw=1.4, color="#0f766e", label="Central Diff $O(h^2)$")
    ax2.axvline(h_opt_cen, color="#0f766e", ls=":", lw=1.1)
    ax2.annotate(f"Optimal $h \\approx 10^{{{int(round(np.log10(h_opt_cen)))}}}$",
                 xy=(h_opt_cen, min_err_cen), xytext=(h_opt_cen * 20, min_err_cen * 40),
                 arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.0), fontsize=8.5, color="#0f766e")
    ax2.set_title("B. Discretization vs. Round-off Error")
    ax2.set_xlabel("Step Size $h$")
    ax2.set_ylabel("Absolute Derivative Error")
    ax2.legend(loc="upper center", frameon=True, facecolor="white")

    out_path = os.path.join(plot_dir, "lab_01_output.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if show and os.environ.get('HEADLESS') != '1':
        plt.show()
    else:
        plt.close(fig)

    results = {
        "lab": 1,
        "title": "Introduction to Computational Physics",
        "v_terminal_ms": round(float(v_term), 3),
        "v_drag_6s_ms": round(float(v_drag[-1]), 3),
        "v_drag_exact_6s_ms": round(float(v_drag_exact[-1]), 3),
        "max_drag_num_err_ms": round(float(np.max(np.abs(v_drag - v_drag_exact))), 4),
        "h_opt_forward": f"{h_opt_fwd:.2e}",
        "min_err_forward": f"{min_err_fwd:.2e}",
        "h_opt_central": f"{h_opt_cen:.2e}",
        "min_err_central": f"{min_err_cen:.2e}",
        "plot": out_path,
    }
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    run_lab(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"))
