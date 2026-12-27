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

"""Lab 6: One-Dimensional Elastic Collision Simulation.
Time-stepped 1D elastic collision between two masses verifying conservation of
linear momentum, kinetic energy, and coefficient of restitution e = 1.
"""
import json, os

def run_lab(plot_dir="plots", show=True):
    os.makedirs(plot_dir, exist_ok=True)
    m1, m2 = 2.0, 3.0       # kg
    v1_i, v2_i = 5.0, -2.0  # m/s
    x1_0, x2_0 = 0.0, 14.0  # m
    r1, r2 = 0.5, 0.5       # radii (m)

    # Exact time of contact: (x2_0 - r2) - (x1_0 + r1) = (v1_i - v2_i) * t_col
    t_col = ((x2_0 - r2) - (x1_0 + r1)) / (v1_i - v2_i)

    # Post-collision analytical elastic velocities
    v1_f = ((m1 - m2) * v1_i + 2 * m2 * v2_i) / (m1 + m2)
    v2_f = ((m2 - m1) * v2_i + 2 * m1 * v1_i) / (m1 + m2)

    dt = 0.005
    t = np.arange(0, 4.0 + dt, dt)
    x1 = np.zeros_like(t)
    x2 = np.zeros_like(t)
    v1 = np.zeros_like(t)
    v2 = np.zeros_like(t)
    x1[0], x2[0] = x1_0, x2_0
    v1[0], v2[0] = v1_i, v2_i
    collided = False

    for i in range(len(t) - 1):
        x1_next = x1[i] + v1[i] * dt
        x2_next = x2[i] + v2[i] * dt
        if (not collided) and (x1_next + r1 >= x2_next - r2):
            v1[i + 1] = v1_f
            v2[i + 1] = v2_f
            collided = True
        else:
            v1[i + 1] = v1[i]
            v2[i + 1] = v2[i]
        x1[i + 1] = x1_next
        x2[i + 1] = x2_next

    p_tot = m1 * v1 + m2 * v2
    ke_tot = 0.5 * m1 * v1**2 + 0.5 * m2 * v2**2
    e_rest = -(v2_f - v1_f) / (v2_i - v1_i)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)

    # Panel 1: Position vs Time
    ax1.plot(t, x1, color="#1d4ed8", lw=2.0, label=f"Mass 1 ($m_1={m1}$ kg)")
    ax1.plot(t, x2, color="#dc2626", lw=2.0, label=f"Mass 2 ($m_2={m2}$ kg)")
    ax1.axvline(t_col, color="#0f766e", ls=":", lw=1.4, label=f"Collision ($t={t_col:.2f}$ s)")
    ax1.set_title("A. 1D Trajectories Before & After Impact")
    ax1.set_xlabel("Time $t$ (s)")
    ax1.set_ylabel("Position $x(t)$ (m)")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.0)

    # Panel 2: Velocities & Conserved Quantities
    ax2.plot(t, v1, color="#1d4ed8", lw=1.8, label=f"$v_1$: {v1_i:.1f} $\\to$ {v1_f:.1f} m/s")
    ax2.plot(t, v2, color="#dc2626", lw=1.8, label=f"$v_2$: {v2_i:.1f} $\\to$ {v2_f:.1f} m/s")
    ax2.plot(t, p_tot, "--", color="#0f766e", lw=1.7, label=f"Total $p = {p_tot[0]:.1f}$ kg$\\cdot$m/s")
    ax2.plot(t, ke_tot / 5.0, ":", color="#d97706", lw=1.8, label=f"Total $KE/5$ ($KE={ke_tot[0]:.1f}$ J)")
    ax2.set_title("B. Velocity Exchange & Conservation Laws")
    ax2.set_xlabel("Time $t$ (s)")
    ax2.set_ylabel("Velocity (m/s) / Scaled Conservation")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.6)

    out_path = os.path.join(plot_dir, "lab_06_output.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if show and os.environ.get('HEADLESS') != '1':
        plt.show()
    else:
        plt.close(fig)

    results = {
        "lab": 6,
        "title": "One-Dimensional Elastic Collision Simulation",
        "m1_kg": m1, "m2_kg": m2,
        "v1_i_ms": v1_i, "v2_i_ms": v2_i,
        "v1_f_ms": round(float(v1_f), 3),
        "v2_f_ms": round(float(v2_f), 3),
        "t_collision_s": round(float(t_col), 3),
        "p_initial": round(float(p_tot[0]), 3),
        "p_final": round(float(p_tot[-1]), 3),
        "ke_initial_J": round(float(ke_tot[0]), 3),
        "ke_final_J": round(float(ke_tot[-1]), 3),
        "restitution_e": round(float(e_rest), 4),
        "plot": out_path,
    }
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    run_lab(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"))
