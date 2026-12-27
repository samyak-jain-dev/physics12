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

"""Lab 7: Inverse Modelling Using Linear Regression.
Recovers gravitational acceleration g from noisy simple pendulum measurements
via Ordinary Least Squares (OLS) linear regression of T^2 = (4*pi^2 / g) * L.
"""
import json, os

def run_lab(plot_dir="plots", show=True):
    os.makedirs(plot_dir, exist_ok=True)
    rng = np.random.default_rng(42)
    g_true = 9.81
    L = np.linspace(0.25, 2.00, 18)
    T_true = 2.0 * np.pi * np.sqrt(L / g_true)
    # Add realistic stopwatch measurement noise (sigma = 0.035 s)
    T_meas = T_true + rng.normal(0.0, 0.035, size=len(L))
    Y = T_meas**2  # Linearized model: Y = slope * L + intercept

    # Closed-form OLS Linear Regression
    L_mean, Y_mean = np.mean(L), np.mean(Y)
    slope = np.sum((L - L_mean) * (Y - Y_mean)) / np.sum((L - L_mean)**2)
    intercept = Y_mean - slope * L_mean
    Y_pred = slope * L + intercept
    residuals = Y - Y_pred

    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((Y - Y_mean)**2)
    r_squared = 1.0 - ss_res / ss_tot
    rmse = np.sqrt(np.mean(residuals**2))

    # Inverse parameter recovery: slope = 4*pi^2 / g => g_est = 4*pi^2 / slope
    g_est = (4.0 * np.pi**2) / slope
    g_err_pct = abs(g_est - g_true) / g_true * 100.0

    # Standard error of slope -> uncertainty in g
    s_err = np.sqrt(ss_res / (len(L) - 2))
    se_slope = s_err / np.sqrt(np.sum((L - L_mean)**2))
    se_g = g_est * (se_slope / slope)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)

    # Panel 1: Linear Regression Fit
    ax1.scatter(L, Y, color="#1d4ed8", s=34, zorder=4, label="Noisy Measurements ($T^2$)")
    ax1.plot(L, Y_pred, color="#dc2626", lw=2.0, label=f"OLS Fit: $T^2 = {slope:.3f}L {intercept:+.3f}$")
    ax1.fill_between(L, Y_pred - 1.96 * s_err, Y_pred + 1.96 * s_err, color="#dc2626", alpha=0.12, label="95% Prediction Band")
    ax1.text(0.05, 0.72, f"$g_{{est}} = {g_est:.3f} \\pm {se_g:.3f}\\;\\text{{m/s}}^2$\n$R^2 = {r_squared:.4f}$",
             transform=ax1.transAxes, fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1"))
    ax1.set_title("A. Inverse Modelling: $T^2$ vs. Length $L$")
    ax1.set_xlabel("Pendulum Length $L$ (m)")
    ax1.set_ylabel("Squared Period $T^2$ ($\\text{s}^2$)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.8)

    # Panel 2: Residual Analysis
    ax2.axhline(0.0, color="#111827", ls="--", lw=1.2)
    ax2.stem(L, residuals, linefmt="#0f766e", markerfmt="o", basefmt=" ")
    ax2.axhline(rmse, color="#d97706", ls=":", lw=1.2, label=f"$\\pm$RMSE ({rmse:.3f} $\\text{{s}}^2$)")
    ax2.axhline(-rmse, color="#d97706", ls=":", lw=1.2)
    ax2.set_title("B. Regression Residual Diagnostics")
    ax2.set_xlabel("Pendulum Length $L$ (m)")
    ax2.set_ylabel("Residual $T^2_{obs} - T^2_{pred}$ ($\\text{s}^2$)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.0)

    out_path = os.path.join(plot_dir, "lab_07_output.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if show and os.environ.get('HEADLESS') != '1':
        plt.show()
    else:
        plt.close(fig)

    results = {
        "lab": 7,
        "title": "Inverse Modelling Using Linear Regression",
        "g_true_ms2": g_true,
        "g_estimated_ms2": round(float(g_est), 3),
        "g_uncertainty_ms2": round(float(se_g), 3),
        "g_error_pct": round(float(g_err_pct), 2),
        "slope_s2_per_m": round(float(slope), 4),
        "intercept_s2": round(float(intercept), 4),
        "r_squared": round(float(r_squared), 4),
        "rmse_s2": round(float(rmse), 4),
        "plot": out_path,
    }
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    run_lab(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"))
