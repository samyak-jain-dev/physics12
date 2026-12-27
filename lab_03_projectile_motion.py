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

"""Lab 3: Projectile Motion Simulation.
2D projectile motion across launch angles in vacuum vs. quadratic air drag
using a pure-NumPy 4th-order Runge-Kutta (RK4) integrator.
"""

def simulate_projectile(v0, angle_deg, k_drag=0.0, g=9.81, dt=0.005):
    th = np.deg2rad(angle_deg)
    s = np.array([0.0, 0.0, v0 * np.cos(th), v0 * np.sin(th)], dtype=float)
    def rhs(state):
        x, y, vx, vy = state
        v = np.hypot(vx, vy)
        return np.array([vx, vy, -k_drag * v * vx, -g - k_drag * v * vy])

    ts, xs, ys = [0.0], [0.0], [0.0]
    t = 0.0
    for _ in range(5000):
        k1 = rhs(s)
        k2 = rhs(s + 0.5 * dt * k1)
        k3 = rhs(s + 0.5 * dt * k2)
        k4 = rhs(s + dt * k3)
        s_next = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t_next = t + dt
        if s_next[1] <= 0.0 and t > 0.0:
            # Linear interpolation to exact ground impact y = 0
            frac = s[1] / (s[1] - s_next[1])
            ts.append(t + frac * dt)
            xs.append(s[0] + frac * (s_next[0] - s[0]))
            ys.append(0.0)
            break
        s, t = s_next, t_next
        ts.append(t)
        xs.append(s[0])
        ys.append(s[1])
    return np.array(ts), np.array(xs), np.array(ys)

def run_lab(plot_dir="plots", show=True):
    os.makedirs(plot_dir, exist_ok=True)
    v0 = 30.0
    g = 9.81
    k_drag = 0.012
    angles = [15, 30, 45, 60, 75]
    colors = ["#0ea5e9", "#0f766e", "#1d4ed8", "#d97706", "#dc2626"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)

    vac_summary = {}
    for ang, col in zip(angles, colors):
        t, x, y = simulate_projectile(v0, ang, k_drag=0.0, g=g)
        ax1.plot(x, y, color=col, lw=1.8, label=rf"${ang}^\circ$ (R={x[-1]:.1f} m)")
        vac_summary[str(ang)] = {"R": round(float(x[-1]), 2), "H": round(float(np.max(y)), 2), "T": round(float(t[-1]), 2)}

    ax1.set_title("A. Vacuum Trajectories ($v_0 = 30$ m/s)")
    ax1.set_xlabel("Horizontal Distance $x$ (m)")
    ax1.set_ylabel("Height $y$ (m)")
    ax1.set_ylim(0, 48)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.0)

    t_v45, x_v45, y_v45 = simulate_projectile(v0, 45, k_drag=0.0, g=g)
    t_d45, x_d45, y_d45 = simulate_projectile(v0, 45, k_drag=k_drag, g=g)

    sweep_angs = np.linspace(15, 75, 61)
    ranges_drag = [simulate_projectile(v0, a, k_drag=k_drag, g=g)[1][-1] for a in sweep_angs]
    opt_idx = int(np.argmax(ranges_drag))
    opt_angle_drag = float(sweep_angs[opt_idx])
    opt_range_drag = float(ranges_drag[opt_idx])
    t_dopt, x_dopt, y_dopt = simulate_projectile(v0, opt_angle_drag, k_drag=k_drag, g=g)

    ax2.plot(x_v45, y_v45, "--", color="#64748b", lw=1.7, label=rf"Vacuum $45^\circ$ (R={x_v45[-1]:.1f} m)")
    ax2.plot(x_d45, y_d45, color="#dc2626", lw=1.9, label=rf"Air Drag $45^\circ$ (R={x_d45[-1]:.1f} m)")
    ax2.plot(x_dopt, y_dopt, color="#0f766e", lw=1.9, label=rf"Air Drag Opt ${opt_angle_drag:.0f}^\circ$ (R={opt_range_drag:.1f} m)")
    ax2.set_title(r"B. Effect of Quadratic Air Drag ($k = 0.012\;\mathrm{m}^{-1}$)")
    ax2.set_xlabel("Horizontal Distance $x$ (m)")
    ax2.set_ylabel("Height $y$ (m)")
    ax2.set_ylim(0, 28)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.0)

    out_path = os.path.join(plot_dir, "lab_03_output.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if show and os.environ.get('HEADLESS') != '1':
        plt.show()
    else:
        plt.close(fig)

    results = {
        "lab": 3,
        "title": "Projectile Motion Simulation",
        "v0_ms": v0,
        "k_drag": k_drag,
        "vac_45_range_m": vac_summary["45"]["R"],
        "vac_45_max_h_m": vac_summary["45"]["H"],
        "vac_45_tof_s": vac_summary["45"]["T"],
        "drag_45_range_m": round(float(x_d45[-1]), 2),
        "drag_opt_angle_deg": round(opt_angle_drag, 1),
        "drag_opt_range_m": round(opt_range_drag, 2),
        "range_reduction_pct": round((1.0 - x_d45[-1] / x_v45[-1]) * 100.0, 1),
        "plot": out_path,
    }
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    run_lab(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"))
