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

"""Lab 5: Introduction to Jerk.
Compares a Trapezoidal Velocity Profile (discontinuous acceleration, impulse jerk)
against a 7-Segment S-Curve Bounded-Jerk Profile for a 10 m rest-to-rest move.
"""
import json, os

def run_lab(plot_dir="plots", show=True):
    os.makedirs(plot_dir, exist_ok=True)
    # Move distance D = 10 m, v_max = 2.0 m/s, a_max = 2.0 m/s^2, j_max = 4.0 m/s^3
    # 7-Segment S-Curve:
    # t_j = a_max / j_max = 0.5 s; accel phase = 2*t_j + t_a_const
    # v_max = a_max * (t_j + t_a_const) => 2.0 = 2.0 * (0.5 + t_a_const) => t_a_const = 0.5 s
    # Total accel time = 1.5 s; distance in accel + decel = v_max * 1.5 = 3.0 m
    # Cruise distance = 10.0 - 3.0 = 7.0 m => t_cruise = 3.5 s; Total T = 6.5 s
    dt = 0.002
    T_total = 6.5
    t = np.arange(0, T_total + dt, dt)

    # S-Curve Jerk definition
    j_max = 4.0
    j_sc = np.zeros_like(t)
    for idx, ti in enumerate(t):
        if ti < 0.5:
            j_sc[idx] = j_max
        elif ti < 1.0:
            j_sc[idx] = 0.0
        elif ti < 1.5:
            j_sc[idx] = -j_max
        elif ti < 5.0:
            j_sc[idx] = 0.0
        elif ti < 5.5:
            j_sc[idx] = -j_max
        elif ti < 6.0:
            j_sc[idx] = 0.0
        elif ti <= 6.5:
            j_sc[idx] = j_max

    a_sc = np.cumsum(j_sc) * dt
    v_sc = np.cumsum(a_sc) * dt
    x_sc = np.cumsum(v_sc) * dt

    # Trapezoidal Profile covering exact same 10 m in 6.5 s (t_acc = 1.5 s, t_cruise = 3.5 s, t_dec = 1.5 s)
    # v_peak = D / (T - t_acc) = 10 / 5.0 = 2.0 m/s; a_trap = 2.0 / 1.5 = 1.3333 m/s^2
    a_trap_val = 2.0 / 1.5
    a_tr = np.zeros_like(t)
    a_tr[t < 1.5] = a_trap_val
    a_tr[(t >= 5.0) & (t <= 6.5)] = -a_trap_val
    v_tr = np.cumsum(a_tr) * dt
    x_tr = np.cumsum(v_tr) * dt
    j_tr = np.gradient(a_tr, dt)  # numerical spikes representing impulses

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.3), constrained_layout=True, sharex=True)
    ax_x, ax_v, ax_a, ax_j = axes.ravel()

    ax_x.plot(t, x_tr, "--", color="#64748b", lw=1.5, label="Trapezoidal")
    ax_x.plot(t, x_sc, color="#1d4ed8", lw=1.9, label="S-Curve (Bounded Jerk)")
    ax_x.set_title("A. Position $x(t)$")
    ax_x.set_ylabel("Position (m)")
    ax_x.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)

    ax_v.plot(t, v_tr, "--", color="#64748b", lw=1.5)
    ax_v.plot(t, v_sc, color="#0f766e", lw=1.9)
    ax_v.set_title("B. Velocity $v(t)$")
    ax_v.set_ylabel("Velocity (m/s)")

    ax_a.plot(t, a_tr, "--", color="#dc2626", lw=1.5, label="Trapezoidal (Step Jumps)")
    ax_a.plot(t, a_sc, color="#1d4ed8", lw=1.9, label="S-Curve (Continuous)")
    ax_a.set_title("C. Acceleration $a(t)$")
    ax_a.set_xlabel("Time $t$ (s)")
    ax_a.set_ylabel("Accel ($\\text{m/s}^2$)")
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.8)

    ax_j.plot(t, np.clip(j_tr, -12, 12), "--", color="#dc2626", lw=1.2, alpha=0.8, label="Trapezoidal (Impulse Spikes)")
    ax_j.plot(t, j_sc, color="#d97706", lw=1.9, label="S-Curve ($\\pm 4.0\\text{ m/s}^3$)")
    ax_j.set_title("D. Jerk $j(t) = da/dt$")
    ax_j.set_xlabel("Time $t$ (s)")
    ax_j.set_ylabel("Jerk ($\\text{m/s}^3$)")
    ax_j.set_ylim(-13, 13)
    ax_j.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.8)

    out_path = os.path.join(plot_dir, "lab_05_output.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if show and os.environ.get('HEADLESS') != '1':
        plt.show()
    else:
        plt.close(fig)

    results = {
        "lab": 5,
        "title": "Introduction to Jerk",
        "distance_m": round(float(x_sc[-1]), 3),
        "total_time_s": T_total,
        "v_max_ms": round(float(np.max(v_sc)), 3),
        "scurve_a_max_ms2": round(float(np.max(a_sc)), 3),
        "scurve_j_max_ms3": j_max,
        "trap_a_jump_ms2": round(a_trap_val, 3),
        "plot": out_path,
    }
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    run_lab(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"))
