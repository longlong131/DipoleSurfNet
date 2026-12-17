from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from palette_config import MODEL_COLORS, NEUTRAL

blue = MODEL_COLORS["DipoleSurfNet_no_e2_vec"]
red = MODEL_COLORS["FIREGNN_NoForce"]
ink = NEUTRAL["ink"]
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.labelcolor": ink,
        "text.color": ink,
        "legend.fontsize": 7.4,
    }
)


def save(name):
    for e in ["pdf", "png", "svg"]:
        plt.savefig("panels/" + name + "." + e, dpi=700)
    plt.close()


Path("panels").mkdir(exist_ok=True)
s = pd.read_csv("summary.csv")
t = pd.read_csv("runs.csv")


def panel():
    f, ax = plt.subplots(figsize=(3.26, 2.10))
    f.subplots_adjust(0.165, 0.225, 0.97, 0.96)
    return ax


ax = panel()
for i, (m, c, l) in enumerate(
    [("Axial", blue, "Axial"), ("FIRE", red, "FIRE-GNN (no forces)")]
):
    v = t[
        t.model.eq(m) & t.level.isin(["lt05", "05to10", "10to30", "ge30"])
    ].accuracy_pct.values.reshape(4, 3)
    ax.errorbar(
        np.arange(4) + i * 0.18 - 0.09,
        v.mean(1),
        yerr=v.std(1, ddof=1),
        fmt="os"[i],
        color=c,
        capsize=2,
        label=l,
        ms=4,
        lw=1,
    )
ax.set(
    xlim=(-0.45, 3.45),
    ylim=(54, 104),
    xticks=range(4),
    xticklabels=["<0.05", "0.05–0.10", "0.10–0.30", "≥0.30"],
    ylabel="Correct order (%)",
    xlabel="PBE |ΔΦ| (eV)",
)
ax.legend(frameon=False, loc="lower right")
save("bins")
for zoom in [False, True]:
    ax = panel()
    for i, (m, c, l) in enumerate(
        [("Axial", blue, "Axial"), ("FIRE", red, "FIRE-GNN (no forces)")]
    ):
        u = s[s.model.eq(m) & s["mode"].eq("coverage") & s.metric.eq("risk_pct")]
        x = u.level.astype(float).values
        ax.fill_between(x, u.low.values, u.high.values, color=c, alpha=0.17, lw=0)
        ax.plot(
            x,
            u.value.values,
            color=c,
            ls=["-", "--"][i],
            label=l,
            marker="os"[i],
            ms=3,
            markevery=[89, 94, 99],
            lw=1.35,
        )
        if not zoom:
            ax.axhline(u.value.iloc[-1], color=c, ls=":", lw=1)
    ax.set(
        xlim=(89.2 if zoom else 0, 100.8 if zoom else 102),
        ylim=(-0.07, 3.18),
        ylabel="Wrong face among selected (%)",
        xlabel="Automatic coverage (%)",
        xticks=[90, 92, 94, 96, 98, 100] if zoom else range(0, 101, 20),
    )
    if not zoom:
        ax.text(5, 2.05, "Random deferral", fontsize=8)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1 if zoom else 0.6), frameon=False)
    save("detail" if zoom else "risk")
