"""第四次作业第2、3题：NumPy KDE 与 MNIST PCA。"""
from pathlib import Path
import hashlib
import json
import platform
import urllib.request

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = BASE / "结果"
DATA = BASE / "数据" / "mnist.npz"
SEED = 20261108
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DATA_HASH = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 11, "axes.titlesize": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.dpi": 240,
})
COLORS = ["#28688C", "#CA753C", "#4C8869", "#8B6595"]


def save_figure(fig, name):
    """同时保存矢量 PDF 和便于 Notebook 显示的 PNG。"""
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(OUT / (name + ".png"), bbox_inches="tight")
    plt.close(fig)


def true_density(x):
    """题目给出的 N(mu, sigma^2)；第一个分量的标准差为 sqrt(0.5)。"""
    normal = lambda t, mu, var: np.exp(-(t-mu)**2/(2*var))/np.sqrt(2*np.pi*var)
    return 0.3*normal(x, -2.0, 0.5) + 0.7*normal(x, 1.0, 1.0)


def kde(grid, samples, bandwidth, kernel="gaussian"):
    """自实现核密度估计：每个样本贡献一个面积为 1/n 的缩放核。"""
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive")
    u = (np.asarray(grid)[:, None] - np.asarray(samples)[None, :])/bandwidth
    if kernel == "gaussian":
        values = np.exp(-u*u/2)/np.sqrt(2*np.pi)
    elif kernel == "epanechnikov":
        values = 0.75*np.maximum(1-u*u, 0)
    else:
        raise ValueError("unknown kernel")
    return values.mean(axis=1)/bandwidth


def run_kde():
    """同一组100个样本用于所有核和带宽，避免样本变化干扰比较。"""
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    component = rng.choice(2, size=100, p=[0.3, 0.7])
    samples = rng.normal(np.where(component == 0, -2.0, 1.0),
                         np.where(component == 0, np.sqrt(0.5), 1.0))
    grid = np.linspace(-10, 10, 8001)
    truth = true_density(grid)
    bandwidths = [0.15, 0.30, 0.60, 1.20]
    kernels = ["gaussian", "epanechnikov"]
    rows, curves = [], {"grid": grid, "truth": truth, "samples": samples}
    for kernel in kernels:
        fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.0), layout="constrained",
                                 sharex=True, sharey=True)
        for ax, h, color in zip(axes.flat, bandwidths, COLORS):
            estimate = kde(grid, samples, h, kernel)
            ise = np.trapezoid((estimate-truth)**2, grid)
            area = np.trapezoid(estimate, grid)
            rows.append([kernel, h, float(ise), float(area)])
            curves[f"{kernel}_{h:.2f}"] = estimate
            ax.plot(grid, truth, color="black", ls="--", lw=1.5, label="True density")
            ax.plot(grid, estimate, color=color, lw=1.6, label="KDE")
            ax.plot(samples, np.zeros_like(samples)-0.012, "|", color="0.55", ms=4)
            ax.set(title=rf"$h={h:.2f}$; ISE = {ise:.4f}", xlim=(-5.5, 5.5),
                   ylim=(-0.025, 0.65), xlabel="$x$", ylabel="Density")
            ax.legend(frameon=False, fontsize=9)
            ax.grid(alpha=0.16)
        save_figure(fig, "kde_"+kernel)
    # ISE 用已知真密度计算，仅用于本题评估，不是实际未知密度时可用的选参器。
    h_grid = np.linspace(0.08, 1.8, 87)
    sweep, best = {}, {}
    fig, ax = plt.subplots(figsize=(7.5, 3.6), layout="constrained")
    for kernel, color in zip(kernels, COLORS):
        values = np.array([np.trapezoid((kde(grid, samples, h, kernel)-truth)**2,
                                      grid) for h in h_grid])
        sweep[kernel] = values
        i = int(np.argmin(values))
        best[kernel] = {"h": float(h_grid[i]), "ise": float(values[i])}
        ax.plot(h_grid, values, color=color, label=kernel.capitalize())
        ax.scatter(h_grid[i], values[i], color=color, zorder=4)
    ax.set(xlabel="Bandwidth $h$", ylabel="Integrated squared error (ISE)",
           title="Bandwidth sensitivity on the same 100 samples")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    save_figure(fig, "kde_ise")
    np.savetxt(OUT/"kde_samples.csv", np.c_[component, samples], delimiter=",",
               header="component,sample", comments="", fmt=["%d", "%.17g"])
    with (OUT/"kde_metrics.csv").open("w", encoding="utf-8") as f:
        f.write("kernel,h,ise,integral\n")
        for row in rows:
            f.write(f"{row[0]},{row[1]:.17g},{row[2]:.17g},{row[3]:.17g}\n")
    np.savetxt(OUT/"kde_bandwidth_sweep.csv",
               np.c_[h_grid, sweep[kernels[0]], sweep[kernels[1]]], delimiter=",",
               header="h,gaussian_ise,epanechnikov_ise", comments="")
    np.savez_compressed(OUT/"kde_arrays.npz", **curves)
    assert all(abs(row[3]-1) < 2e-4 for row in rows)
    result = {"seed": SEED, "n": 100, "component_counts": np.bincount(component).tolist(),
              "metrics": rows, "best_on_grid": best}
    (OUT/"kde_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("第2题：", json.dumps(result, ensure_ascii=False, indent=2))
    return result


def load_mnist():
    """读取标准 MNIST NPZ 镜像；只返回官方训练集，不拼入测试集。"""
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        temp = DATA.with_suffix(".part")
        urllib.request.urlretrieve(URL, temp)
        # 下载完成后先验证文件结构，再替换目标文件，防止使用中断下载。
        with np.load(temp, allow_pickle=False) as f:
            assert f["x_train"].shape == (60000, 28, 28)
            assert f["y_train"].shape == (60000,)
        temp.replace(DATA)
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError("MNIST checksum mismatch")
    with np.load(DATA, allow_pickle=False) as f:
        images, labels = f["x_train"], f["y_train"]
    assert images.shape == (60000, 28, 28) and labels.shape == (60000,)
    assert images.dtype == np.uint8 and images.min() == 0 and images.max() == 255
    # 统一除以255仅改变方差、平方误差的尺度，不改变主成分方向及解释率。
    return images.reshape(60000, 784).astype(np.float64)/255, labels


def principal_components(centered):
    """题目要求的 1/n 协方差与 numpy.linalg.eigh；不调用 PCA 封装。"""
    covariance = centered.T @ centered / len(centered)
    values, vectors = np.linalg.eigh(covariance)
    values, vectors = values[::-1], vectors[:, ::-1]
    raw_min = float(values.min())
    assert raw_min > -1e-10*max(1.0, values[0])
    values = np.maximum(values, 0)  # 仅截断浮点舍入产生的微小负特征值。
    # 固定特征向量正负号，方便复现散点图；不改变任何投影子空间。
    pivots = np.argmax(np.abs(vectors), axis=0)
    vectors *= np.where(vectors[pivots, np.arange(784)] < 0, -1.0, 1.0)
    orth_error = np.max(np.abs(vectors.T @ vectors-np.eye(784)))
    eigen_error = np.linalg.norm(covariance @ vectors-vectors*values)/np.linalg.norm(covariance)
    assert orth_error < 1e-10 and eigen_error < 1e-10
    assert np.isclose(values.sum(), np.sum(centered**2)/len(centered), rtol=1e-11)
    return values, vectors, {"raw_min_eigenvalue": raw_min,
                            "orthogonality_error": float(orth_error),
                            "eigen_equation_relative_error": float(eigen_error)}


def run_pca():
    """全训练集拟合 PCA；两数字的可视化重新以子集均值中心化并拟合。"""
    OUT.mkdir(exist_ok=True)
    x, labels = load_mnist()
    mean = x.mean(axis=0)
    centered = x-mean
    values, vectors, checks = principal_components(centered)
    ratio = np.cumsum(values)/values.sum()
    k90 = int(np.searchsorted(ratio, 0.90)+1)
    ks = np.arange(1, 785)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), layout="constrained")
    axes[0].plot(ks, values, color=COLORS[0])
    axes[0].set(xlim=(1, 150), xlabel="Component index", ylabel="Eigenvalue",
                title="Leading eigenvalues (first 150)")
    axes[1].plot(ks, ratio, color=COLORS[0])
    axes[1].axhline(.9, ls="--", color="0.5")
    axes[1].axvline(k90, ls=":", color=COLORS[1])
    axes[1].scatter([k90], [ratio[k90-1]], color=COLORS[1], zorder=3)
    axes[1].text(k90+15, .72, rf"$k_0={k90}$")
    axes[1].set(xlabel="Number of components $k$", ylabel="Cumulative variance ratio",
                title="Variance explained", xlim=(0, 784), ylim=(0, 1.03))
    for ax in axes:
        ax.grid(alpha=0.2)
    save_figure(fig, "pca_variance")
    rng = np.random.default_rng(SEED)
    index = int(rng.integers(len(x)))
    sample = x[index]
    codes = (sample-mean) @ vectors
    # 对 k=0,...,784 全部维数计算真实重构误差，不仅画五个指定点。
    reconstruction = mean + np.cumsum(vectors*codes, axis=1).T
    errors = np.r_[np.sum((sample-mean)**2), np.sum((reconstruction-sample)**2, axis=1)]
    tail = np.r_[np.cumsum((codes**2)[::-1])[::-1], 0.0]
    assert np.allclose(errors, tail, atol=1e-10)
    assert np.all(np.diff(errors) <= 1e-10) and errors[-1] < 1e-20
    show_k = [5, 30, 50, 100, 400]
    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout="constrained")
    ax.plot(np.arange(785), errors, color=COLORS[0])
    ax.scatter(show_k, errors[show_k], color=COLORS[1], zorder=3)
    ax.set(xlabel="Number of components $k$", ylabel=r"$e(k)=\|x-\tilde{x}\|_2^2$",
           title=f"Training image #{index}, digit {labels[index]}", xlim=(0, 784))
    ax.grid(alpha=0.2)
    save_figure(fig, "pca_error")
    fig, axes = plt.subplots(1, 6, figsize=(9, 2.05), layout="constrained")
    displayed = [sample] + [reconstruction[k-1] for k in show_k]
    for ax, image, title in zip(axes, displayed, ["Original"]+[f"$k={k}$" for k in show_k]):
        # 只在显示时截到[0,1]；误差使用未截断的数学重构。
        ax.imshow(np.clip(image.reshape(28, 28), 0, 1), cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    save_figure(fig, "pca_reconstruction")
    # 选择0与1；所有该两类训练图均参与两种投影，不因方法不同而改变样本。
    mask = np.isin(labels, [0, 1])
    subset = x[mask]
    subset_mean = subset.mean(axis=0)
    subset -= subset_mean
    subset_values, subset_vectors, subset_checks = principal_components(subset)
    random_rng = np.random.default_rng(SEED+1)
    v1, v2 = random_rng.normal(size=(2, 784))
    u1 = v1/np.linalg.norm(v1)
    residual = v2-u1*(u1 @ v2)
    u2 = residual/np.linalg.norm(residual)
    random_u = np.column_stack([u1, u2])
    assert np.allclose(random_u.T @ random_u, np.eye(2), atol=1e-12)
    coordinates = [subset @ random_u, subset @ subset_vectors[:, :2]]
    retained, separation = [], []
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), layout="constrained")
    sub_labels = labels[mask]
    for ax, z, name in zip(axes, coordinates, ["Random orthonormal projection", "Top-2 subset PCA"]):
        retained.append(float(np.sum(z*z)/np.sum(subset*subset)))
        class_means = [z[sub_labels == digit].mean(axis=0) for digit in [0, 1]]
        within = sum(np.sum((z[sub_labels == digit]-mu)**2)
                     for digit, mu in zip([0, 1], class_means))/len(z)
        separation.append(float(np.sum((class_means[0]-class_means[1])**2)/within))
        for digit, color in zip([0, 1], COLORS):
            ax.scatter(*z[sub_labels == digit].T, s=3, alpha=.27,
                       color=color, edgecolors="none", label=f"Digit {digit}")
        ax.set(title=name, xlabel="Coordinate 1", ylabel="Coordinate 2")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(frameon=False, markerscale=3)
        ax.grid(alpha=.15)
    save_figure(fig, "pca_projection")
    np.savetxt(OUT/"pca_spectrum.csv", np.c_[ks, values, ratio], delimiter=",",
               header="k,eigenvalue,cumulative_ratio", comments="")
    np.savetxt(OUT/"pca_reconstruction_error.csv", np.c_[np.arange(785), errors], delimiter=",",
               header="k,squared_error", comments="")
    np.savetxt(OUT/"pca_projections.csv", np.c_[np.flatnonzero(mask), sub_labels, *coordinates],
               delimiter=",", header="training_index,label,random_1,random_2,pca_1,pca_2", comments="")
    np.savez_compressed(OUT/"pca_arrays.npz", mean=mean, eigenvalues=values,
                        components=vectors, selected_image=sample, reconstructed=reconstruction,
                        errors=errors, subset_mean=subset_mean, random_directions=random_u,
                        subset_components=subset_vectors[:, :2], subset_eigenvalues=subset_values)
    result = {"seed": SEED, "n": 60000, "d": 784, "scale": "pixel / 255",
              "k90": k90, "ratio_before": float(ratio[k90-2]), "ratio_at": float(ratio[k90-1]),
              "total_variance": float(values.sum()), "sample_index_zero_based": index,
              "sample_label": int(labels[index]), "errors": {str(k): float(errors[k]) for k in [0]+show_k+[784]},
              "subset_digits": [0, 1], "subset_counts": [int(np.sum(sub_labels == i)) for i in [0, 1]],
              "retained_variance_random_pca": retained, "separation_ratio_random_pca": separation,
              "checks_full": checks, "checks_subset": subset_checks,
              "data_url": URL, "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest()}
    (OUT/"pca_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("第3题：", json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    environment = {"python": platform.python_version(), "numpy": np.__version__,
                   "matplotlib": matplotlib.__version__, "platform": platform.platform()}
    (OUT/"environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    print("运行环境：", environment)
    run_kde()
    run_pca()
