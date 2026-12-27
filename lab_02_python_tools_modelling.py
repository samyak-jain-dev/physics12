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

"""Lab 2: Python Tools for Physics Modelling.
Modelling a nonlinear and damped simple pendulum using NumPy (RK4 integrator)
and Matplotlib, with phase-space visualization.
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
    g = 9.81      # m/s^2
    L = 1.0       # m
    omega0 = np.sqrt(g / L)
    theta0_deg = 60.0
    theta0 = np.deg2rad(theta0_deg)
    t_eval = np.linspace(0.0, 10.0, 1001)

    def make_rhs(b_over_m=0.0, linear=False):
        def rhs(t, y):
            th, om = y
            restoring = (g / L) * th if linear else (g / L) * np.sin(th)
            return np.array([om, -b_over_m * om - restoring])
        return rhs

    y_lin = rk4_integrate(make_rhs(0.0, True), [theta0, 0.0], t_eval)
    y_nl = rk4_integrate(make_rhs(0.0, False), [theta0, 0.0], t_eval)
    y_dmp = rk4_integrate(make_rhs(0.35, False), [theta0, 0.0], t_eval)

    def est_period(t_arr, y_arr):
        crossings = np.where((y_arr[:-1] > 0) & (y_arr[1:] <= 0))[0]
        if len(crossings) >= 2:
            t_c = []
            for idx in crossings:
                frac = y_arr[idx] / (y_arr[idx] - y_arr[idx + 1])
                t_c.append(t_arr[idx] + frac * (t_arr[idx + 1] - t_arr[idx]))
            return float(np.mean(np.diff(t_c)))
        return 0.0

    T_lin = 2 * np.pi / omega0
    T_nl = est_period(t_eval, y_nl[0])
    period_shift_pct = (T_nl - T_lin) / T_lin * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)

    ax1.plot(t_eval, np.rad2deg(y_lin[0]), "--", color="#64748b", lw=1.5, label=f"Small-Angle Linear (T={T_lin:.3f} s)")
    ax1.plot(t_eval, np.rad2deg(y_nl[0]), color="#1d4ed8", lw=1.8, label=f"Nonlinear Undamped (T={T_nl:.3f} s)")
    ax1.plot(t_eval, np.rad2deg(y_dmp[0]), color="#dc2626", lw=1.6, label="Nonlinear Damped ($b/m=0.35$)")
    ax1.set_title(r"A. Pendulum Response ($\theta_0 = 60^\circ, L = 1.0$ m)")
    ax1.set_xlabel("Time $t$ (s)")
    ax1.set_ylabel(r"Angle $\theta(t)$ (deg)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.0)

    ax2.plot(np.rad2deg(y_nl[0]), y_nl[1], color="#1d4ed8", lw=1.6, label="Undamped Closed Orbit")
    ax2.plot(np.rad2deg(y_dmp[0]), y_dmp[1], color="#dc2626", lw=1.5, label="Damped Inward Spiral")
    ax2.scatter([theta0_deg], [0.0], color="#0f766e", s=36, zorder=5, label=r"Start $(60^\circ, 0)$")
    ax2.scatter([0.0], [0.0], color="#111827", marker="x", s=45, zorder=5, label="Equilibrium $(0, 0)$")
    ax2.set_title(r"B. Phase-Space Portrait ($\dot{\theta}$ vs. $\theta$)")
    ax2.set_xlabel(r"Angle $\theta$ (deg)")
    ax2.set_ylabel(r"Angular Velocity $\dot{\theta}$ (rad/s)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)

    out_path = os.path.join(plot_dir, "lab_02_output.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if show and os.environ.get('HEADLESS') != '1':
        plt.show()
    else:
        plt.close(fig)

    results = {
        "lab": 2,
        "title": "Python Tools for Physics Modelling",
        "L_m": L,
        "theta0_deg": theta0_deg,
        "T_linear_s": round(T_lin, 4),
        "T_nonlinear_s": round(T_nl, 4),
        "period_increase_pct": round(period_shift_pct, 2),
        "damped_final_amp_deg": round(float(np.max(np.abs(np.rad2deg(y_dmp[0, -200:])))), 2),
        "plot": out_path,
    }
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    run_lab(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"))
