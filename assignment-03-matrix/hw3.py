"""第三次作业第5题：矩阵分解、线性方程组与线性回归。

运行：python hw3.py
全部数值、数组和图形保存在与本文件同级的“结果”目录。
"""

from pathlib import Path
import contextlib
import json
import platform
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


class OutputLog:
    """同时向屏幕和文本文件输出，便于核对完整实验结果。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def configure_figures():
    """统一图形字体与线宽；优先宋体，缺少时使用可用中文字体。"""
    available = {font.name for font in font_manager.fontManager.ttflist}
    chinese = next((name for name in ["Songti SC", "SimSun", "Noto Serif CJK SC",
                                     "Source Han Serif SC", "PingFang SC"]
                    if name in available), "DejaVu Serif")
    english = "Times New Roman" if "Times New Roman" in available else "DejaVu Serif"
    plt.rcParams.update({
        "font.family": [english, chinese], "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "mathtext.fontset": "stix",
        "axes.unicode_minus": False, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.7,
        "grid.alpha": 0.22, "grid.linewidth": 0.6,
        "figure.dpi": 150, "savefig.dpi": 220,
        "pdf.fonttype": 42,
    })


def save_figure(fig, directory, name):
    """同时保存矢量PDF和高分辨率PNG；报告使用PDF。"""
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(directory / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def run_experiments(output_dir):
    """按原题顺序完成两项任务，并检查各个数学恒等式。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays_dir = output_dir / "数组"
    arrays_dir.mkdir(exist_ok=True)
    np.set_printoptions(precision=12, threshold=np.inf, linewidth=160)
    arrays = {}
    validations = {}

    def verify(name, condition):
        validations[name] = bool(condition)
        if not condition:
            raise AssertionError(name)

    # Task 1 / Step 1：矩阵1范数为最大列绝对值和，2范数为最大奇异值。
    np.random.seed(42)  # 保持原题指定随机种子和随机数生成顺序。
    A = np.random.rand(40, 40)
    B = np.random.rand(30, 50)
    b = np.random.rand(40)
    B_1_norm = np.linalg.norm(B, 1)
    B_2_norm = np.linalg.norm(B, 2)
    A_fro_norm = np.linalg.norm(A, "fro")
    assert(np.isclose(B_1_norm, 17.9567, atol=1e-4))
    assert(np.isclose(B_2_norm, 19.5112, atol=1e-4))
    assert(np.isclose(A_fro_norm, 23.1322, atol=1e-4))

    # Step 2：C对称，故用eigh得到实特征值和正交特征向量。
    # A A^T总是半正定；本例A满秩，因此C正定。
    C = A @ A.T
    eigenvalues_C, eigenvectors_C = np.linalg.eigh(C)
    min_eigenvalue, max_eigenvalue = eigenvalues_C[0], eigenvalues_C[-1]
    min_eigenvector, max_eigenvector = eigenvectors_C[:, 0], eigenvectors_C[:, -1]
    assert(np.isclose(max_eigenvalue, 404.5649, atol=1e-4))
    assert(np.isclose(min_eigenvalue, 0.0072, atol=1e-4))
    assert(np.allclose(max_eigenvalue * max_eigenvector, C @ max_eigenvector, atol=1e-4))
    verify("C最小特征对", np.allclose(C @ min_eigenvector, min_eigenvalue * min_eigenvector))
    verify("C特征向量正交", np.allclose(eigenvectors_C.T @ eigenvectors_C, np.eye(40)))
    verify("C特征分解重构", np.allclose(eigenvectors_C @ np.diag(eigenvalues_C) @ eigenvectors_C.T, C))
    verify("A满秩且C正定", np.linalg.matrix_rank(A) == 40 and min_eigenvalue > 0)

    # Step 3：完整SVD使用矩形Σ，维度为(30,30)·(30,50)·(50,50)。
    # 原题的经济型SVD同样正确；此处保留完整正交基。
    U_B, S_B, Vt_B = np.linalg.svd(B, full_matrices=True)
    S_B_matrix = np.zeros(B.shape)
    S_B_matrix[np.arange(len(S_B)), np.arange(len(S_B))] = S_B
    assert(np.isclose(S_B[0], 19.5112, atol=1e-4))
    assert(np.isclose(U_B @ S_B_matrix @ Vt_B, B, atol=1e-4).all())
    verify("B左奇异向量正交", np.allclose(U_B.T @ U_B, np.eye(30)))
    verify("B右奇异向量正交", np.allclose(Vt_B @ Vt_B.T, np.eye(50)))
    verify("谱范数等于最大奇异值", np.isclose(B_2_norm, S_B[0]))

    # Step 4：仅保留首个奇异三元组；切片保持二维，避免广播错误。
    U_B_top = U_B[:, :1]
    Vt_B_top = Vt_B[:1, :]
    S_B_top_matrix = np.diag(S_B[:1])
    B_approx = U_B_top @ S_B_top_matrix @ Vt_B_top
    error = np.linalg.norm(B - B_approx, "fro")
    B_fro_norm = np.linalg.norm(B, "fro")
    rank1_relative_error = error / B_fro_norm
    rank1_energy_ratio = S_B[0] ** 2 / np.sum(S_B ** 2)
    theoretical_rank1_error = np.sqrt(np.sum(S_B[1:] ** 2))
    verify("秩一重构的秩", np.linalg.matrix_rank(B_approx) == 1)
    verify("秩一误差等于尾部奇异值平方和开方", np.isclose(error, theoretical_rank1_error))

    # Step 5：直接求解线性方程组，避免显式求逆。
    x = np.linalg.solve(A, b)
    residual = A @ x - b
    assert(np.linalg.norm(residual) < 1e-10)
    linear_residual_norm = np.linalg.norm(residual)
    linear_backward_error = linear_residual_norm / (np.linalg.norm(A, 2) * np.linalg.norm(x) + np.linalg.norm(b))
    arrays.update(A=A, B=B, b=b, C=C, eigenvalues_C=eigenvalues_C,
                  eigenvectors_C=eigenvectors_C, max_eigenvector=max_eigenvector,
                  min_eigenvector=min_eigenvector, U_B=U_B, S_B=S_B, Vt_B=Vt_B,
                  S_B_matrix=S_B_matrix, U_B_top=U_B_top, Vt_B_top=Vt_B_top,
                  S_B_top_matrix=S_B_top_matrix, B_approx=B_approx,
                  B_rank1_residual=B-B_approx, x=x, linear_residual=residual)

    # Task 2：严格保留原题第二次设种子及数据生成方式。
    np.random.seed(42)
    m, n = 100, 5
    X = np.random.rand(m, n)
    true_w = np.random.rand(n)
    true_b = np.random.rand(1)
    y = X @ true_w + true_b + 0.1 * np.random.randn(m)
    X_aug = np.hstack((X, np.ones((m, 1))))

    # w的前5项是特征系数，最后一项是偏置。
    # 求解(X^T X)w=X^T y，与题目要求的闭式解等价，但不显式求逆。
    w = np.linalg.solve(X_aug.T @ X_aug, X_aug.T @ y)
    w_lstsq, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
    y_pred = X_aug @ w
    mse = np.mean((y_pred - y) ** 2)

    # 测试集沿用当前随机流；使用同一组真实参数，不能重新采样模型。
    m_test = 50
    X_test = np.random.rand(m_test, n)
    y_test = X_test @ true_w + true_b + 0.1 * np.random.randn(m_test)
    X_test_aug = np.hstack((X_test, np.ones((m_test, 1))))
    y_pred_test = X_test_aug @ w
    mse_test = np.mean((y_pred_test - y_test) ** 2)
    true_parameters = np.concatenate((true_w, true_b))
    train_residual = y - y_pred
    test_residual = y_test - y_pred_test
    train_r2 = 1 - np.sum(train_residual ** 2) / np.sum((y - np.mean(y)) ** 2)
    test_r2 = 1 - np.sum(test_residual ** 2) / np.sum((y_test - np.mean(y_test)) ** 2)
    normal_equation_residual = np.linalg.norm(X_aug.T @ (X_aug @ w - y))
    verify("训练和测试矩阵维度", X_aug.shape == (100, 6) and X_test_aug.shape == (50, 6))
    verify("训练设计矩阵满列秩", np.linalg.matrix_rank(X_aug) == 6)
    verify("正规方程与lstsq一致", np.allclose(w, w_lstsq, rtol=1e-10, atol=1e-10))
    verify("正规方程一阶条件", normal_equation_residual < 1e-10)
    verify("包含截距时训练残差均值为零", abs(np.mean(train_residual)) < 1e-12)
    verify("训练MSE参考值", np.isclose(mse, 0.011202163191029658, rtol=1e-10))
    arrays.update(X=X, true_w=true_w, true_b=true_b, y=y, X_aug=X_aug, w=w,
                  w_lstsq=w_lstsq, y_pred=y_pred, X_test=X_test, y_test=y_test,
                  X_test_aug=X_test_aug, y_pred_test=y_pred_test,
                  true_parameters=true_parameters, train_residual=train_residual,
                  test_residual=test_residual)

    # 部分文件系统不区分大小写，B/b与X/x必须使用不同的描述性文件名。
    array_files = {name: f"{name}.csv" for name in arrays}
    array_files.update(B="矩阵B.csv", b="右端向量b.csv", X="训练特征X.csv", x="线性方程解x.csv")
    metrics = {
        "seed": 42,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "matplotlib": matplotlib.__version__, "system": platform.system(),
                        "machine": platform.machine()},
        "task1": {
            "B_1_norm": float(B_1_norm), "B_2_norm": float(B_2_norm), "A_fro_norm": float(A_fro_norm),
            "max_eigenvalue": float(max_eigenvalue), "min_eigenvalue": float(min_eigenvalue),
            "max_eigenvector": max_eigenvector.tolist(), "min_eigenvector": min_eigenvector.tolist(),
            "eigenvalues_C": eigenvalues_C.tolist(), "singular_values_B": S_B.tolist(),
            "svd_shapes": [list(U_B.shape), list(S_B_matrix.shape), list(Vt_B.shape)],
            "svd_reconstruction_error": float(np.linalg.norm(B-U_B @ S_B_matrix @ Vt_B, "fro")),
            "rank1_error": float(error), "B_fro_norm": float(B_fro_norm),
            "rank1_relative_error": float(rank1_relative_error),
            "rank1_energy_ratio": float(rank1_energy_ratio),
            "theoretical_rank1_error": float(theoretical_rank1_error),
            "linear_residual_norm": float(linear_residual_norm),
            "linear_backward_error": float(linear_backward_error),
            "condition_number_A": float(np.linalg.cond(A)),
            "max_eigenpair_residual": float(np.linalg.norm(C @ max_eigenvector - max_eigenvalue * max_eigenvector)),
            "min_eigenpair_residual": float(np.linalg.norm(C @ min_eigenvector - min_eigenvalue * min_eigenvector)),
        },
        "task2": {
            "train_samples": m, "test_samples": m_test, "features": n, "noise_std": 0.1,
            "true_parameters": true_parameters.tolist(), "estimated_parameters": w.tolist(),
            "parameter_errors": (w - true_parameters).tolist(),
            "parameter_error_norm": float(np.linalg.norm(w-true_parameters)),
            "lstsq_parameter_difference": float(np.linalg.norm(w-w_lstsq)),
            "train_mse": float(mse), "test_mse": float(mse_test),
            "train_rmse": float(np.sqrt(mse)), "test_rmse": float(np.sqrt(mse_test)),
            "train_r2": float(train_r2), "test_r2": float(test_r2),
            "train_residual_mean": float(np.mean(train_residual)),
            "test_residual_mean": float(np.mean(test_residual)),
            "condition_number_X_aug": float(np.linalg.cond(X_aug)),
            "condition_number_normal_matrix": float(np.linalg.cond(X_aug.T @ X_aug)),
            "normal_equation_residual": float(normal_equation_residual),
        },
        "teacher_assertions_passed": 9,
        "additional_validations": validations,
        "array_shapes": {name: list(value.shape) for name, value in arrays.items()},
        "array_files": array_files,
    }

    # CSV保留17位有效数字，NPZ保留原始float64；没有省略任何数组元素。
    for name, value in arrays.items():
        np.savetxt(arrays_dir / array_files[name], value, delimiter=",", fmt="%.17g")
    np.savetxt(output_dir / "数组索引.csv",
               np.array([[name, array_files[name], "x".join(map(str, value.shape))]
                         for name, value in arrays.items()]),
               delimiter=",", fmt="%s", header="variable,file,shape", comments="")
    np.savez_compressed(output_dir / "全部数组.npz", **arrays)
    (output_dir / "实验结果.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savetxt(output_dir / "参数对照.csv", np.column_stack((true_parameters, w, w-true_parameters)),
               delimiter=",", fmt="%.17g", header="true,estimated,error", comments="")
    for name, targets, predictions, errors in [("训练集预测", y, y_pred, train_residual),
                                               ("测试集预测", y_test, y_pred_test, test_residual)]:
        np.savetxt(output_dir / f"{name}.csv", np.column_stack((np.arange(1, len(targets)+1), targets, predictions, errors)),
                   delimiter=",", fmt=["%d", "%.17g", "%.17g", "%.17g"], header="sample,target,prediction,residual", comments="")

    print("任务1：矩阵分解与线性方程组")
    for key, value in metrics["task1"].items():
        print(f"{key}: {value}")
    print("\n任务2：线性回归")
    for key, value in metrics["task2"].items():
        print(f"{key}: {value}")
    print(f"\n原题断言：9/9通过；补充验证：{sum(validations.values())}/{len(validations)}通过。")
    print("\n全部数组（保持原始行列顺序，显示12位小数；CSV保留17位有效数字）：")
    for name, value in arrays.items():
        print(f"\n{name}, shape={value.shape}\n{value}")

    configure_figures()
    blue, orange = "#245B82", "#D37938"
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
    axes[0].semilogy(np.arange(1, 41), eigenvalues_C[::-1], color=blue, marker="o", markersize=3)
    axes[0].set(title="(a) 对称矩阵的特征值谱", xlabel="降序编号", ylabel=r"$\lambda_i(C)$")
    axes[1].semilogy(np.arange(1, 31), S_B, color=orange, marker="o", markersize=3)
    axes[1].set(title="(b) 矩阵的奇异值谱", xlabel="降序编号", ylabel=r"$\sigma_i(B)$")
    for ax in axes:
        ax.grid(True, which="both")
    save_figure(fig, output_dir, "矩阵谱")

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.45), layout="constrained")
    image = axes[0].imshow(B, cmap="viridis", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    axes[1].imshow(B_approx, cmap="viridis", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    fig.colorbar(image, ax=axes[:2], shrink=0.82, label="矩阵元素值")
    maximum = np.max(np.abs(B-B_approx))
    image_residual = axes[2].imshow(B-B_approx, cmap="RdBu_r", vmin=-maximum, vmax=maximum,
                                  aspect="auto", interpolation="nearest")
    fig.colorbar(image_residual, ax=axes[2], shrink=0.82, label="残差")
    for ax, title in zip(axes, ["(a) 原矩阵", "(b) 最优秩一近似", "(c) 重构残差"]):
        ax.set(title=title, xlabel="列下标", ylabel="行下标")
    save_figure(fig, output_dir, "秩一近似")

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.8), layout="constrained")
    axes[0, 0].scatter(y, y_pred, s=20, color=blue, alpha=0.65, label="训练集")
    axes[0, 0].scatter(y_test, y_pred_test, s=24, marker="^", color=orange, alpha=0.85, label="测试集")
    lower = min(y.min(), y_test.min(), y_pred.min(), y_pred_test.min()) - 0.1
    upper = max(y.max(), y_test.max(), y_pred.max(), y_pred_test.max()) + 0.1
    axes[0, 0].plot([lower, upper], [lower, upper], "--", color="0.4", linewidth=1, label="预测值 = 观测值")
    axes[0, 0].set(title="(a) 预测值与观测值", xlabel="带噪声的观测值", ylabel="预测值", xlim=(lower, upper), ylim=(lower, upper))
    axes[0, 0].legend(loc="upper left")
    axes[0, 1].scatter(y_pred, train_residual, s=20, color=blue, alpha=0.65, label="训练集")
    axes[0, 1].scatter(y_pred_test, test_residual, s=24, marker="^", color=orange, alpha=0.85, label="测试集")
    axes[0, 1].axhline(0, color="0.4", linestyle="--", linewidth=1)
    axes[0, 1].set(title="(b) 残差分布", xlabel="预测值", ylabel="观测值 − 预测值")
    axes[0, 1].legend()
    positions = np.arange(6)
    axes[1, 0].bar(positions-0.18, true_parameters, 0.36, color=blue, label="真实参数")
    axes[1, 0].bar(positions+0.18, w, 0.36, color=orange, label="估计参数")
    axes[1, 0].set_xticks(positions, [r"$w_1$", r"$w_2$", r"$w_3$", r"$w_4$", r"$w_5$", r"$b$"])
    axes[1, 0].set(title="(c) 六个参数的估计结果", ylabel="参数值")
    axes[1, 0].legend()
    bars = axes[1, 1].bar(["训练集", "测试集"], [mse, mse_test], color=[blue, orange], width=0.5)
    axes[1, 1].axhline(0.01, color="0.4", linestyle="--", linewidth=1, label="噪声方差 0.01")
    axes[1, 1].bar_label(bars, fmt="%.6f", padding=4, fontsize=9)
    axes[1, 1].set(title="(d) 均方误差", ylabel="MSE", ylim=(0, max(mse, mse_test)*1.4))
    axes[1, 1].legend(loc="upper right")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    save_figure(fig, output_dir, "线性回归")
    return metrics


if __name__ == "__main__":
    result_dir = Path(__file__).resolve().parent / "结果"
    result_dir.mkdir(exist_ok=True)
    with (result_dir / "完整输出.txt").open("w", encoding="utf-8") as result_log:
        with contextlib.redirect_stdout(OutputLog(sys.stdout, result_log)):
            run_experiments(result_dir)
