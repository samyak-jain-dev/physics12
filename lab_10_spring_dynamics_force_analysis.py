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

"""Lab 10: Spring Dynamics and Force Analysis.
Mass-spring-damper dynamics across Underdamped, Critically Damped, and Overdamped
regimes with restoring/damping force decomposition and mechanical energy decay
using a pure-NumPy RK4 solver.
"""

def rk4_integrate(rhs, y0, t_eval):
    y = np.zeros((len(t_eval), len(y0)), dtype=float)
    y[0] = y0
    for i in range(len(t_eval) - 1):
        dt = t_eval[i + 1] - t_eval[i]
        t = t_eval[i]
        yi = y[i]
        k1 = rhs(t, yi)
        k2 = rhs(t + 0.5 * dt, yi + 0.5 * dt * k1)
        k3 = rhs(t + 0.5 * dt, yi + 0.5 * dt * k2)
        k4 = rhs(t + dt, yi + dt * k3)
        y[i + 1] = yi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y.T

def run_lab(plot_dir="plots", show=True):
    os.makedirs(plot_dir, exist_ok=True)
    m = 1.0
    k = 16.0
    omega0 = np.sqrt(k / m)
    c_crit = 2.0 * np.sqrt(k * m)
    x0, v0 = 0.5, 0.0
    t_eval = np.linspace(0.0, 6.0, 601)

    def solve_msd(zeta):
        c = zeta * c_crit
        def rhs(t, s):
            return np.array([s[1], -(c / m) * s[1] - (k / m) * s[0]])
        sol = rk4_integrate(rhs, [x0, v0], t_eval)
        return sol[0], sol[1], c

    x_u, v_u, c_u = solve_msd(0.15)
    x_c, v_c, c_c = solve_msd(1.00)
    x_o, v_o, c_o = solve_msd(2.00)

    F_spring = -k * x_u
    F_damp = -c_u * v_u
    F_net = F_spring + F_damp
    E_pot = 0.5 * k * x_u**2
    E_kin = 0.5 * m * v_u**2
    E_tot = E_pot + E_kin

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)

    ax1.plot(t_eval, x_u, color="#1d4ed8", lw=1.9, label=r"Underdamped ($\zeta = 0.15$)")
    ax1.plot(t_eval, x_c, color="#0f766e", lw=2.0, label=r"Critically Damped ($\zeta = 1.0$)")
    ax1.plot(t_eval, x_o, "--", color="#dc2626", lw=1.8, label=r"Overdamped ($\zeta = 2.0$)")
    ax1.axhline(0.0, color="#64748b", lw=0.8)
    ax1.set_title("A. Mass-Spring-Damper Regimes ($k=16$ N/m)")
    ax1.set_xlabel("Time $t$ (s)")
    ax1.set_ylabel("Displacement $x(t)$ (m)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.0)

    ax2.plot(t_eval, F_spring, color="#1d4ed8", lw=1.7, label="Spring Force $F_s = -kx$")
    ax2.plot(t_eval, F_damp, color="#d97706", lw=1.6, label=r"Damping Force $F_d = -c\dot{x}$")
    ax2.plot(t_eval, F_net, "--", color="#dc2626", lw=1.4, label=r"Net Force $F_{net} = m\ddot{x}$")
    ax2.axhline(0.0, color="#64748b", lw=0.8)
    ax2.set_title(r"B. Force Analysis (Underdamped, $\zeta = 0.15$)")
    ax2.set_xlabel("Time $t$ (s)")
    ax2.set_ylabel("Force (N)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.8)

    out_path = os.path.join(plot_dir, "lab_10_output.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if show and os.environ.get('HEADLESS') != '1':
        plt.show()
    else:
        plt.close(fig)

    results = {
        "lab": 10,
        "title": "Spring Dynamics and Force Analysis",
        "m_kg": m, "k_Nm": k,
        "omega0_rads": round(float(omega0), 3),
        "c_crit_Nsm": round(float(c_crit), 3),
        "initial_energy_J": round(float(E_tot[0]), 3),
        "underdamped_energy_6s_J": round(float(E_tot[-1]), 4),
        "energy_dissipated_pct": round(float((1.0 - E_tot[-1] / E_tot[0]) * 100.0), 2),
        "peak_spring_force_N": round(float(np.max(np.abs(F_spring))), 3),
        "peak_damping_force_N": round(float(np.max(np.abs(F_damp))), 3),
        "plot": out_path,
    }
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    run_lab(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"))
