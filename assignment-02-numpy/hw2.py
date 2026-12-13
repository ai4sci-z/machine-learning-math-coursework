"""机器学习数学导引第二次作业，第 7 题：NumPy 基础练习。

运行：python hw2.py；所有数组、数值核验和图片写入同目录的“结果”。
"""

# %% setup
from pathlib import Path
import json
import platform
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = ROOT / "结果"
OUT.mkdir(exist_ok=True)
np.set_printoptions(threshold=sys.maxsize, precision=16, linewidth=180)
plt.rcParams.update({"font.size": 11, "mathtext.fontset": "cm",
                     "axes.unicode_minus": False, "figure.dpi": 150,
                     "savefig.dpi": 240, "pdf.fonttype": 42})
# 中英文采用衬线字体；未安装宋体时采用 Matplotlib 可找到的中文字体。
available_fonts = {f.name for f in font_manager.fontManager.ttflist}
zh = next((f for f in ["Songti SC", "SimSun", "Noto Serif CJK SC",
                      "STSong", "DejaVu Sans"] if f in available_fonts), "DejaVu Sans")
en = "Times New Roman" if "Times New Roman" in available_fonts else "DejaVu Serif"
plt.rcParams["font.family"] = [en, zh]
results = {}


def record(name, value):
    """保留全部数值，同时写出完整文本；不以省略号截断矩阵。"""
    results[name] = np.asarray(value)
    print(f"\n{name}, shape={results[name].shape}:\n{results[name]}")


def save_figure(fig, name):
    """PNG 供查看，矢量 PDF 供报告排版；notebook 中同时显示图片。"""
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    try:
        from IPython import get_ipython
        from IPython.display import display, Image
        if get_ipython() is not None:
            display(Image(filename=str(OUT / f"{name}.png")))
    except ImportError:
        return
    finally:
        plt.close(fig)


# %% task1_step1
# 常量矩阵、固定随机种子、等差向量。使用题目断言对应的传统随机数接口。
A = np.full((30, 40), 7)
np.random.seed(42)
B = np.random.randint(0, 100, size=(40, 20))
x = np.arange(5, 101, 5)

assert A.shape == (30, 40)
assert B.shape == (40, 20)
assert B[0][0] == 51
assert x.tolist() == [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
for name, value in [("A", A), ("B", B), ("x", x)]:
    record(name, value)
print("Step 1 completed.")

# %% task1_step2
# @ 为矩阵乘法；E @ x 沿长度为 20 的维度收缩，结果为 (30,)。
C = A @ B
D = np.ones_like(C)
E = C + D
y = E @ x

assert C.shape == (30, 20)
assert D.shape == (30, 20)
assert E.shape == (30, 20)
assert y.shape == (30,)
assert y[0] == 14641130
for name, value in [("C", C), ("D", D), ("E", E), ("y", y)]:
    record(name, value)
print("Step 2 completed.")

# %% task1_step3
# Python 从 0 编号，因此第二行索引为 1；复制后重塑，不修改原矩阵 B。
row_2_B = B[1, :].copy()
reshaped_row_2_B = row_2_B.reshape(4, 5)
transposed_reshaped_row_2_B = reshaped_row_2_B.T

assert row_2_B.shape == (20,)
assert reshaped_row_2_B.shape == (4, 5)
assert transposed_reshaped_row_2_B.shape == (5, 4)
assert transposed_reshaped_row_2_B[-1][-1] == 46
for name, value in [("row_2_B", row_2_B), ("reshaped_row_2_B", reshaped_row_2_B),
                    ("transposed_reshaped_row_2_B", transposed_reshaped_row_2_B)]:
    record(name, value)
print("Step 3 completed.\nTask 1 completed successfully!")

# %% task2_normalization
def column_normalization():
    """沿 axis=0 计算列统计量，(6,3) 与 (3,) 通过广播完成标准化。"""
    np.random.seed(123)
    data = np.random.rand(6, 3) * 10
    column_means = np.mean(data, axis=0)
    # 题目使用总体标准差：ddof=0，方差的分母是行数 6。
    column_stds = np.std(data, axis=0, ddof=0)
    normalized_data = (data - column_means) / column_stds
    assert np.allclose(np.mean(normalized_data, axis=0), 0)
    assert np.allclose(np.std(normalized_data, axis=0), 1)
    for name, value in [("data", data), ("column_means", column_means),
                        ("column_stds", column_stds), ("normalized_data", normalized_data)]:
        record(name, value)
    record("normalized_column_means", normalized_data.mean(axis=0))
    record("normalized_column_stds", normalized_data.std(axis=0, ddof=0))
    print("Column normalization completed successfully!")
    return data, normalized_data


data, normalized_data = column_normalization()

# %% task2_distance
def distance_calculation():
    """(5,2)-(2,) 得到差向量，再逐行求平方和开根号。"""
    P = np.array([[1.0, 5.0], [2.0, 6.0], [3.0, 7.0], [4.0, 8.0], [5.0, 9.0]])
    Q = np.array([1.0, 10.0])
    diff_vectors = P - Q
    distances = np.sqrt(np.sum(diff_vectors ** 2, axis=1))
    assert diff_vectors.shape == (5, 2)
    assert distances.shape == (5,)
    assert np.isclose(distances[1], 4.1231, atol=1e-4)
    for name, value in [("P", P), ("Q", Q), ("diff_vectors", diff_vectors),
                        ("distances", distances)]:
        record(name, value)
    print("Distance calculation completed successfully!")
    return P, Q, distances


P, Q, distances = distance_calculation()

# %% task2_grid
def outer_sum_grid():
    """将向量扩展为列和行，由 (10,1)+(1,10) 广播为 (10,10)。"""
    V1 = np.arange(1, 11)
    V2 = np.arange(10, 0, -1)
    V1_reshaped = V1[:, np.newaxis]
    V2_reshaped = V2[np.newaxis, :]
    grid = V1_reshaped + V2_reshaped
    for name, value in [("V1", V1), ("V2", V2), ("V1_reshaped", V1_reshaped),
                        ("V2_reshaped", V2_reshaped), ("grid", grid)]:
        record(name, value)
    return grid


def plot_grid(grid):
    """完整呈现 100 个网格数值、坐标含义及色标，不进行插值平滑。"""
    fig, ax = plt.subplots(figsize=(7.1, 5.8), constrained_layout=True)
    im = ax.imshow(grid, cmap="viridis", interpolation="nearest", vmin=2, vmax=20)
    cbar = fig.colorbar(im, ax=ax, pad=0.04, ticks=np.arange(2, 21, 2))
    cbar.set_label("元素值（V1 + V2）")
    ax.set_xticks(np.arange(10), np.arange(10, 0, -1))
    ax.set_yticks(np.arange(10), np.arange(1, 11))
    ax.set_xlabel("V2 的元素值（列）")
    ax.set_ylabel("V1 的元素值（行）")
    ax.set_title("广播外和网格", pad=14)
    # 每个方格写出整数；按背景亮度选择前景色，保证可读性。
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(grid[i, j]), ha="center", va="center",
                    color="white" if grid[i, j] < 12 else "#162436", fontsize=10)
    ax.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
    ax.grid(which="minor", color="white", alpha=0.18, linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)
    save_figure(fig, "01-外和网格")
    print("Outer sum grid visualization completed successfully!")


grid = outer_sum_grid()
plot_grid(grid)

# %% supplementary_figures
# 以下两图用于核对和解释结果；计算本身已在上述题目单元中完成。
fig, axes = plt.subplots(1, 2, figsize=(8.7, 4.7), constrained_layout=True)
for ax, values, title, color_map in zip(axes, [data, normalized_data],
        ["标准化前", "标准化后"], ["YlGnBu", "RdBu_r"]):
    kwargs = {"vmin": -2, "vmax": 2} if title == "标准化后" else {"vmin": 0, "vmax": 10}
    im = ax.imshow(values, cmap=color_map, aspect="auto", **kwargs)
    fig.colorbar(im, ax=ax, shrink=0.85, pad=0.035, label="数值")
    ax.set_title(title)
    ax.set_xticks(range(3), [1, 2, 3])
    ax.set_yticks(range(6), range(1, 7))
    ax.set_xlabel("列（特征）")
    ax.set_ylabel("行（样本）")
    for i in range(6):
        for j in range(3):
            rgba = im.cmap(im.norm(values[i, j]))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center",
                    color="white" if luminance < 0.55 else "#202020", fontsize=11)
save_figure(fig, "02-按列标准化")

fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.4), constrained_layout=True)
ax = axes[0]
for i, point in enumerate(P):
    ax.plot([Q[0], point[0]], [Q[1], point[1]], color="#64748b", linewidth=1, alpha=0.55)
    ax.annotate(rf"$P_{i+1}$", point, xytext=(7, 0), textcoords="offset points")
ax.scatter(P[:, 0], P[:, 1], s=45, color="#23679b", zorder=3, label="数据点")
ax.scatter(*Q, s=70, color="#ae4141", marker="*", zorder=4, label="查询点")
ax.annotate(r"$Q=(1,10)$", Q, xytext=(8, 4), textcoords="offset points")
ax.set(xlabel=r"$x_1$", ylabel=r"$x_2$", title="二维点与查询点", xlim=(0, 6), ylim=(4, 11))
ax.set_aspect("equal")
ax.grid(alpha=0.2)
axes[1].bar(np.arange(1, 6), distances, color="#23679b", width=0.6)
axes[1].set(xlabel="数据点编号", ylabel="欧氏距离", title="到查询点的距离", ylim=(0, 5.8))
axes[1].set_xticks(np.arange(1, 6))
axes[1].grid(axis="y", alpha=0.2)
axes[1].set_axisbelow(True)
for i, value in enumerate(distances, 1):
    axes[1].text(i, value + 0.08, f"{value:.4f}", ha="center", fontsize=10)
save_figure(fig, "03-欧氏距离")

# %% export
# 独立核对：利用常量矩阵的结构、已知平方距离和网格解析式验证结果。
assert np.array_equal(C, np.broadcast_to(7 * B.sum(axis=0), C.shape))
assert np.all(y == 7 * np.dot(B.sum(axis=0), x) + x.sum())
assert np.allclose(distances ** 2, [25, 17, 13, 13, 17])
assert np.array_equal(grid, 11 + np.arange(10)[:, None] - np.arange(10)[None, :])
np.savez_compressed(OUT / "全部数组.npz", **results)
for name, value in results.items():
    fmt = "%d" if np.issubdtype(value.dtype, np.integer) else "%.17g"
    np.savetxt(OUT / f"{name}.csv", value, delimiter=",", fmt=fmt)

summary = {
    "environment": {"python": platform.python_version(), "numpy": np.__version__,
                    "matplotlib": matplotlib.__version__, "platform": platform.platform()},
    "seeds": {"B": 42, "data": 123},
    "ddof": 0,
    "arrays": {name: {"shape": list(value.shape), "dtype": str(value.dtype),
                       "values": value.tolist()} for name, value in results.items()},
    "checks": {"B_0_0": int(B[0, 0]), "y_all_equal": bool(np.all(y == y[0])),
               "y_0": int(y[0]), "transpose_last": int(transposed_reshaped_row_2_B[-1, -1]),
               "max_abs_normalized_mean": float(abs(normalized_data.mean(axis=0)).max()),
               "max_abs_normalized_std_error": float(abs(normalized_data.std(axis=0) - 1).max()),
               "grid_min": int(grid.min()), "grid_max": int(grid.max())},
    "figures": ["01-外和网格.png", "02-按列标准化.png", "03-欧氏距离.png"],
}
(ROOT / "report_data.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("\n独立数值核对完成。环境：", summary["environment"])
print("标准化最大均值误差：", summary["checks"]["max_abs_normalized_mean"])
print("标准化最大标准差误差：", summary["checks"]["max_abs_normalized_std_error"])
print("完整数组、图表及核验数据已保存。")
