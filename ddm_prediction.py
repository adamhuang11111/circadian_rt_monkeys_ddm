import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import quad

base = "/home/v0427533/Documents/Github-Own/circadian_rt_monkeys_ddm"
df = pd.read_csv(f"{base}/accuracy_vs_mean_rt.csv")

T = 2.0  # cutoff at 2 seconds

def f_upper(t, a, v, z, n_terms=50):
    """Density of hitting upper boundary at time t."""
    prefactor = (np.pi / a**2) * np.exp(v * (a - z) - v**2 * t / 2.0)
    series = 0.0
    for k in range(1, n_terms + 1):
        series += k * np.sin(k * np.pi * z / a) * np.exp(-k**2 * np.pi**2 * t / (2 * a**2))
    return prefactor * series


def ddm_predictions(a, v_range, T=7.0):
    """Compute accuracy and overall mean RT for a range of drift rates.

    Error RTs (lower boundary + timeout) are assigned mean = 1.0s (uniform 0-2 placeholder).
    Overall mean RT = (E[t|correct]*P(correct) + 1.0*(P(error)+P(omitted))) / 1
    """
    z = a / 2.0
    results = []
    for v in v_range:
        # P(correct) and E[t|correct]
        p_correct, _ = quad(lambda t: f_upper(t, a, v, z), 1e-6, T, limit=100)
        if p_correct > 1e-10:
            mean_rt_correct_num, _ = quad(lambda t: t * f_upper(t, a, v, z), 1e-6, T, limit=100)
            mean_rt_correct = mean_rt_correct_num / p_correct
        else:
            mean_rt_correct = np.nan
            mean_rt_correct_num = 0.0

        # P(error) = hitting lower boundary
        p_error, _ = quad(lambda t: f_upper(t, a, -v, a - z), 1e-6, T, limit=100)

        p_omitted = max(1.0 - p_correct - p_error, 0.0)
        accuracy = p_correct / (p_correct + p_error + p_omitted)

        # Overall mean RT: correct uses actual RT, errors use 1.0s placeholder
        p_not_correct = p_error + p_omitted
        overall_mean_rt = mean_rt_correct_num + p_not_correct * 1.0  # weighted sum (total prob = 1)

        results.append({
            "v": v, "accuracy": accuracy,
            "mean_rt_correct": mean_rt_correct,
            "mean_rt": overall_mean_rt,
            "p_correct": p_correct, "p_error": p_error, "p_omitted": p_omitted
        })
    return pd.DataFrame(results)


monkeys = ["Baldface", "Goku", "Virgil"]
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
colors_data = {"Morning": "gold", "Noon": "orange", "Afternoon": "steelblue"}

v_range = np.linspace(0.05, 6.0, 300)
boundary_params = [(0.5, "--", 1.5), (0.8, "-", 2.0), (1.2, ":", 1.5)]

for ax, monkey in zip(axes, monkeys):
    sub = df[df["subject"] == monkey]

    for sess_name, color in colors_data.items():
        s = sub[sub["session"] == sess_name]
        ax.scatter(s["mean_rt"], s["accuracy"], alpha=0.5, s=20, label=sess_name, color=color)

    for a, ls, lw in boundary_params:
        pred = ddm_predictions(a, v_range, T=T)
        pred = pred.dropna(subset=["mean_rt"])
        ax.plot(pred["mean_rt"], pred["accuracy"], ls, color="black", lw=lw,
                label=f"DDM (a={a})")

    ax.set_title(monkey)
    ax.set_xlabel("Overall Mean RT (s)")
    if ax == axes[0]:
        ax.set_ylabel("Accuracy")
    ax.set_ylim(0.3, 1.05)
    ax.legend(fontsize=7, loc="upper right")

plt.suptitle("Accuracy vs Overall Mean RT: Data + Two-Boundary DDM (cutoff=2s, error RT=1.0s)",
             y=1.02, fontsize=11)
plt.tight_layout()
out_png = f"{base}/ddm_accuracy_vs_rt.png"
plt.savefig(out_png, dpi=150, bbox_inches="tight")
print(f"Saved: {out_png}")
