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

"""Lab 8: Introduction to Robotic Inverse Kinematics.
Analytical 2-DOF planar robotic manipulator IK (Elbow-Up & Elbow-Down solutions)
and continuous circular end-effector trajectory tracking.
"""
import json, os

def ik_2dof(x, y, L1, L2, elbow="down"):
    r2 = x**2 + y**2
    cos_t2 = np.clip((r2 - L1**2 - L2**2) / (2.0 * L1 * L2), -1.0, 1.0)
    sin_t2 = np.sqrt(1.0 - cos_t2**2) * (1.0 if elbow == "down" else -1.0)
    t2 = np.arctan2(sin_t2, cos_t2)
    k1 = L1 + L2 * cos_t2
    k2 = L2 * sin_t2
    t1 = np.arctan2(y, x) - np.arctan2(k2, k1)
    return t1, t2

def fk_2dof(t1, t2, L1, L2):
    x1, y1 = L1 * np.cos(t1), L1 * np.sin(t1)
    x2, y2 = x1 + L2 * np.cos(t1 + t2), y1 + L2 * np.sin(t1 + t2)
    return (0.0, x1, x2), (0.0, y1, y2)

def run_lab(plot_dir="plots", show=True):
    os.makedirs(plot_dir, exist_ok=True)
    L1, L2 = 1.0, 0.8
    # Target point for dual-solution illustration
    xt, yt = 1.1, 0.7
    t1_d, t2_d = ik_2dof(xt, yt, L1, L2, elbow="down")
    t1_u, t2_u = ik_2dof(xt, yt, L1, L2, elbow="up")

    # Circular trajectory inside workspace
    phi = np.linspace(0, 2 * np.pi, 120)
    cx, cy, rad = 1.0, 0.45, 0.35
    tx = cx + rad * np.cos(phi)
    ty = cy + rad * np.sin(phi)
    th1_arr, th2_arr = np.zeros_like(phi), np.zeros_like(phi)
    max_fk_err = 0.0
    for i in range(len(phi)):
        th1_arr[i], th2_arr[i] = ik_2dof(tx[i], ty[i], L1, L2, elbow="down")
        xs, ys = fk_2dof(th1_arr[i], th2_arr[i], L1, L2)
        max_fk_err = max(max_fk_err, np.hypot(xs[2] - tx[i], ys[2] - ty[i]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)

    # Panel 1: Workspace + Dual IK Configurations + Circular Path
    ang_w = np.linspace(0, 2 * np.pi, 200)
    ax1.plot((L1 + L2) * np.cos(ang_w), (L1 + L2) * np.sin(ang_w), ":", color="#94a3b8", lw=1.2, label="Workspace Outer/Inner")
    ax1.plot(abs(L1 - L2) * np.cos(ang_w), abs(L1 - L2) * np.sin(ang_w), ":", color="#94a3b8", lw=1.2)
    ax1.plot(tx, ty, "--", color="#0f766e", lw=1.6, label="Target Circular Path")

    xd, yd = fk_2dof(t1_d, t2_d, L1, L2)
    xu, yu = fk_2dof(t1_u, t2_u, L1, L2)
    ax1.plot(xd, yd, "o-", color="#1d4ed8", lw=2.4, ms=5, label="Elbow-Down IK")
    ax1.plot(xu, yu, "s-", color="#dc2626", lw=2.4, ms=5, label="Elbow-Up IK")
    ax1.scatter([xt], [yt], color="#111827", s=55, zorder=6)
    ax1.set_aspect("equal")
    ax1.set_xlim(-0.3, 1.95)
    ax1.set_ylim(-0.35, 1.85)
    ax1.set_title("A. 2-DOF Planar Arm IK & Workspace")
    ax1.set_xlabel("$x$ (m)")
    ax1.set_ylabel("$y$ (m)")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", fontsize=7.5)

    # Panel 2: Joint Angles along Circular Path
    ax2.plot(np.rad2deg(phi), np.rad2deg(th1_arr), color="#1d4ed8", lw=2.0, label="Shoulder Joint $\\theta_1(t)$")
    ax2.plot(np.rad2deg(phi), np.rad2deg(th2_arr), color="#dc2626", lw=2.0, label="Elbow Joint $\\theta_2(t)$")
    ax2.set_title("B. Joint Angles Along Circular Path")
    ax2.set_xlabel("Path Parameter $\\phi$ (deg)")
    ax2.set_ylabel("Joint Angle (deg)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.0)

    out_path = os.path.join(plot_dir, "lab_08_output.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if show and os.environ.get('HEADLESS') != '1':
        plt.show()
    else:
        plt.close(fig)

    results = {
        "lab": 8,
        "title": "Introduction to Robotic Inverse Kinematics",
        "L1_m": L1, "L2_m": L2,
        "target_xy": [xt, yt],
        "elbow_down_deg": [round(float(np.rad2deg(t1_d)), 2), round(float(np.rad2deg(t2_d)), 2)],
        "elbow_up_deg": [round(float(np.rad2deg(t1_u)), 2), round(float(np.rad2deg(t2_u)), 2)],
        "max_fk_verification_err_m": f"{max_fk_err:.2e}",
        "workspace_range_m": [round(abs(L1 - L2), 2), round(L1 + L2, 2)],
        "plot": out_path,
    }
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    run_lab(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"))
