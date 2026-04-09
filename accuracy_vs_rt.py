import pandas as pd
import matplotlib.pyplot as plt
import os

base = "/home/v0427533/Documents/Github-Own/circadian_rt_monkeys_ddm"
summary_dir = os.path.join(base, "sessions level summary 1")
rt_dir = os.path.join(base, "sessions level summary")

monkeys = ["Baldface", "Goku", "Virgil"]

all_merged = []

for monkey in monkeys:
    # Load accuracy data
    acc_df = pd.read_csv(os.path.join(summary_dir, f"{monkey}_sessions.csv"))
    acc_df["accuracy"] = acc_df["n_correct"] / (
        acc_df["n_correct"] + acc_df["n_omitted"] + acc_df["n_missed"]
    )

    # Load RT data, trim to 5th-95th percentile per session
    rt_df = pd.read_csv(os.path.join(rt_dir, f"{monkey}_sessions.csv"))

    def trim_and_agg(g):
        q05 = g["rt"].quantile(0.05)
        q95 = g["rt"].quantile(0.95)
        trimmed = g[(g["rt"] >= q05) & (g["rt"] <= q95)]
        error_rt_mean = (q05 + q95) / 2.0  # uniform(q05, q95) mean
        return pd.Series({
            "sum_correct_rt": trimmed["rt"].sum(),
            "n_trimmed_correct": len(trimmed),
            "error_rt_mean": error_rt_mean,
        })

    rt_agg = rt_df.groupby(["subject", "date", "session"]).apply(trim_and_agg).reset_index()

    # Merge on subject, date, session
    merged = acc_df.merge(rt_agg, on=["subject", "date", "session"], how="inner")

    # Overall mean RT: trimmed correct RTs + error RTs assumed uniform(q05, q95)
    n_error = merged["n_omitted"] + merged["n_missed"]
    n_total = merged["n_trimmed_correct"] + n_error
    merged["mean_rt"] = (merged["sum_correct_rt"] + n_error * merged["error_rt_mean"]) / n_total

    all_merged.append(merged)

df = pd.concat(all_merged, ignore_index=True)

# Remove outliers using 1.5x IQR on mean_rt, per monkey
def remove_outliers_iqr(group):
    q1 = group["mean_rt"].quantile(0.25)
    q3 = group["mean_rt"].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return group[(group["mean_rt"] >= lower) & (group["mean_rt"] <= upper)]

n_before = len(df)
df = df.groupby("subject", group_keys=False).apply(remove_outliers_iqr).reset_index(drop=True)
print(f"Removed {n_before - len(df)} outlier sessions (IQR on mean_rt per monkey)")

# Save CSV
out_csv = os.path.join(base, "accuracy_vs_mean_rt.csv")
df[["subject", "date", "session", "accuracy", "mean_rt"]].to_csv(out_csv, index=False)
print(f"Saved CSV: {out_csv}  ({len(df)} rows)")

# Plot
fig, axes = plt.subplots(1, len(monkeys), figsize=(5 * len(monkeys), 5), sharey=True)
colors = {"Morning": "gold", "Noon": "orange", "Afternoon": "steelblue"}

for ax, monkey in zip(axes, monkeys):
    sub = df[df["subject"] == monkey]
    for sess_name, color in colors.items():
        s = sub[sub["session"] == sess_name]
        ax.scatter(s["mean_rt"], s["accuracy"], alpha=0.5, s=20, label=sess_name, color=color)
    ax.set_title(monkey)
    ax.set_xlabel("Mean RT (s)")
    if ax == axes[0]:
        ax.set_ylabel("Accuracy")
    ax.legend(fontsize=8)

plt.suptitle("Accuracy vs Mean RT per Session", y=1.02)
plt.tight_layout()
out_png = os.path.join(base, "accuracy_vs_mean_rt.png")
plt.savefig(out_png, dpi=150, bbox_inches="tight")
print(f"Saved plot: {out_png}")
