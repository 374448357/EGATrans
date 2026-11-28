"""Fig.4 SELEX性质图。直接运行本文件，读取下方路径中的原数据并保存图片。
输入是原图的3张DataFrame：逐序列性质、已计算组成CI、已计算编辑距离。
保留原历史ELOA集合与统计口径，不重新筛选、计算MFE或bootstrap。
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.patches import Patch

# 原始数据沿用历史 fig3 文件名，本文件按当前稿件顺序输出 Fig.4。
DATA_ROOT = Path('/public/home/yangxing/code/Aptamer_Affinity/review')
DATA_DIR = DATA_ROOT / 'fig3_table3_20260919/revision_v2_fig3/source_data'
PER_SEQUENCE_CSV = DATA_DIR / 'fig3_per_sequence.csv'
SUMMARY_CSV = DATA_DIR / 'fig3_summary_ci.csv'
DISTANCE_CSV = DATA_DIR / 'fig3_distance_pairs.csv.gz'
OUTPUT_DIR = Path(__file__).resolve().parent / 'generated' / 'fig4'

GROUPS = ("Model-selected", "SELEX-reference")
COLORS = ("#527CAC", "#D57865")
LENGTHS = (20, 36)
COUNTS = (10000, 9988)
DPI = 600
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans"],
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "svg.fonttype": "none",
    "svg.hashsalt": "eloa-property-comparison",
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#343434",
    "axes.labelcolor": "#222222",
    "text.color": "#222222",
    "xtick.color": "#343434",
    "ytick.color": "#343434",
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.pad": 3,
    "ytick.major.pad": 3,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.facecolor": "white",
    "hatch.linewidth": 0.4,
})
def decorate(ax, letter, title):
    ax.text(-0.19, 1.085, letter, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="baseline")
    ax.set_title(title, loc="left", pad=12, fontweight="normal")
    ax.grid(axis="y", color="#E7E7E7", linewidth=0.45)
def legend(fig, y=0.985):
    handles = [Patch(facecolor=c, edgecolor=c, label=g) for g, c in zip(GROUPS, COLORS)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, y),
               ncol=2, handlelength=1.1, handleheight=0.8,
               handletextpad=0.5, columnspacing=2.0, borderaxespad=0)
def histogram(ax, values, bins, color, group, panel, rows, linestyle="-"):
    # Equal rational boundaries must not drift into adjacent bins through float roundoff.
    counts, edges = np.histogram(np.round(values, 12), bins=np.round(bins, 12))
    assert counts.sum() == len(values)
    frequency = counts / counts.sum() * 100
    ax.stairs(frequency, edges, fill=True, facecolor=color, alpha=0.20, linewidth=0)
    ax.stairs(frequency, edges, color=color, linewidth=1.25, linestyle=linestyle)
    for low, high, count, percent in zip(edges[:-1], edges[1:], counts, frequency):
        rows.append({"panel": panel, "group": group, "bin_left": low,
                     "bin_right": high, "count": int(count), "percent": percent,
                     "last_bin_includes_right_edge": bool(high == edges[-1])})
    return frequency.max()
def plot_selex(data, summary, pairs, output_dir):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    edge_test, _ = np.histogram(np.round([0.5, 0.6, 0.7, 1.0], 12),
                               bins=np.round(np.linspace(0, 1, 11), 12))
    assert edge_test[5:8].tolist() == [1, 1, 1] and edge_test[-1] == 1
    histogram_rows, base_rows, mfe_rows, audit = [], [], [], {}
    fig = plt.figure(figsize=(170 / 25.4, 124 / 25.4), dpi=150)
    grid = fig.add_gridspec(2, 2, left=0.105, right=0.976, bottom=0.115,
                           top=0.855, wspace=0.38, hspace=0.70)
    a, b, c, d = [fig.add_subplot(grid[i, j]) for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    for ax, letter, title in zip([a, b, c, d], "abcd", [
        "Nucleotide composition", "GC content", "Within-library diversity", "Predicted folding energy"
    ]):
        decorate(ax, letter, title)
    legend(fig)

    maxima = {"gc": 0, "distance": 0}
    for i, (group, color, length, n) in enumerate(zip(GROUPS, COLORS, LENGTHS, COUNTS)):
        rows = data.loc[data.group == group]
        p = pairs.loc[pairs.group == group]
        stats = summary.loc[summary.group == group].set_index("metric")
        base_stats = stats.loc[[f"fraction_{base}" for base in "ACGT"]]
        means = rows[[f"fraction_{base}" for base in "ACGT"]].mean().to_numpy()
        assert np.allclose(means, base_stats.estimate)
        error = np.array([base_stats.estimate - base_stats.ci_low,
                          base_stats.ci_high - base_stats.estimate]) * 100
        x = np.arange(4) + (i - 0.5) * 0.36
        bars = a.bar(x, means * 100, width=0.32, color=color, alpha=0.90,
                     edgecolor=color, linewidth=0.6, zorder=3)
        a.errorbar(x, means * 100, yerr=error, fmt="none", ecolor="#303030",
                   linewidth=0.7, capsize=2, capthick=0.7, zorder=4)
        for xpos, mean, upper in zip(x, means, base_stats.ci_high):
            a.annotate(f"{mean * 100:.1f}", (xpos + (0.12 if i == 0 else -0.12), upper * 100),
                       xytext=(0, 4), textcoords="offset points",
                       ha="right" if i == 0 else "left", va="bottom", fontsize=9)
        for base, v, low, high in zip("ACGT", means, base_stats.ci_low, base_stats.ci_high):
            base_rows.append({"group": group, "base": base, "mean_percent": v * 100,
                              "ci95_low_percent": low * 100, "ci95_high_percent": high * 100})
        maxima["gc"] = max(maxima["gc"], histogram(
            b, rows.gc_percent.to_numpy(), np.linspace(0, 100, 11), color, group,
            "b_gc_content", histogram_rows, ("-", "--")[i]))
        distance = p.edit_distance.to_numpy() / length
        # A common width of 0.1 avoids implying a smooth density for discrete distances.
        maxima["distance"] = max(maxima["distance"], histogram(
            c, distance, np.linspace(0, 1, 11), color, group,
            "c_normalized_edit_distance", histogram_rows, ("-", "--")[i]))
        audit[group] = {"n_sequences": n, "length_nt": length,
                        "distance_sample_n": 1000, "distance_pair_count": len(p),
                        "gc_mean_percent": float(rows.gc_percent.mean()),
                        "normalized_distance_mean": float(distance.mean())}
        for j, key in enumerate(("DNA_Mathews2004", "RNA_Turner2004")):
            values = (rows[f"mfe_{key}"] / rows.length_nt).to_numpy()
            assert np.isfinite(values).all()
            q0, q1, q2, q3, q4 = np.percentile(values, [0, 25, 50, 75, 100])
            position = 3 - j * 2 + (0.32 if i == 0 else -0.32)
            d.bxp([{"med": q2, "q1": q1, "q3": q3, "whislo": q0, "whishi": q4,
                    "mean": values.mean(), "fliers": []}], positions=[position],
                  vert=False, widths=0.40, patch_artist=True, manage_ticks=False,
                  showmeans=True, showfliers=False,
                  boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.65, "linewidth": 0.8},
                  whiskerprops={"color": color, "linewidth": 0.65, "alpha": 0.65},
                  capprops={"color": color, "linewidth": 0.65, "alpha": 0.65},
                  medianprops={"color": "#222222", "linewidth": 1},
                  meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": color,
                             "markersize": 3.5, "markeredgewidth": 0.9})
            mfe_rows.append({"group": group, "parameterization": key, "n_sequences": n,
                             "min": q0, "q25": q1, "median": q2, "q75": q3, "max": q4,
                             "mean": values.mean(), "zero_count": int((values == 0).sum())})

    a.set(xticks=range(4), xticklabels=list("ACGT"), ylabel="Base fraction (%)",
          xlim=(-0.6, 3.6), ylim=(0, 42), yticks=[0, 10, 20, 30, 40])
    a.tick_params(axis="x", length=0)
    b.set(xlabel="GC content (%)", ylabel="Sequences (%)", xlim=(0, 100),
          xticks=[0, 25, 50, 75, 100], ylim=(0, np.ceil(maxima["gc"] / 10) * 10 + 5))
    c.set(xlabel="Edit distance / sequence length", ylabel="Pairs (%)", xlim=(0, 1),
          xticks=[0, 0.25, 0.5, 0.75, 1], xticklabels=["0", "0.25", "0.50", "0.75", "1"],
          ylim=(0, np.ceil(maxima["distance"] / 10) * 10 + 5))
    d.grid(False)
    d.grid(axis="x", color="#E7E7E7", linewidth=0.45)
    d.set(yticks=[3, 1], yticklabels=["DNA", "RNA"], ylim=(0.2, 3.8),
          xlim=(-0.72, 0.025), xticks=[-0.6, -0.4, -0.2, 0],
          xlabel="MFE (kcal mol$^{-1}$ nt$^{-1}$)")
    d.tick_params(axis="y", length=0)
    d.spines["left"].set_visible(False)
    d.axvline(0, color="#A6A6A6", linewidth=0.6, linestyle=":", zorder=0)
    assert min(row["min"] for row in mfe_rows) > d.get_xlim()[0]
    assert max(row["max"] for row in mfe_rows) < d.get_xlim()[1]
    for ext in ("pdf","svg","png"):
        fig.savefig(output_dir / ("Fig4_SELEX."+ext),dpi=DPI)
    plt.close(fig)


if __name__ == '__main__':
    per_sequence = pd.read_csv(PER_SEQUENCE_CSV)
    summary = pd.read_csv(SUMMARY_CSV)
    distance_pairs = pd.read_csv(DISTANCE_CSV)
    plot_selex(per_sequence, summary, distance_pairs, OUTPUT_DIR)
    print(f'Fig.4 已保存到：{OUTPUT_DIR}')

