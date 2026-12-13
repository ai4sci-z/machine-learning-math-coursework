import random
from collections import Counter

import matplotlib.pyplot as plt


def coin_toss_simulation(num_tosses=100, seed=None):
    """模拟公平硬币投掷，并输出频数、比例和饼图。"""
    # 边界检查：投掷次数必须是正整数，避免除零或无意义输入。
    if not isinstance(num_tosses, int) or num_tosses <= 0:
        raise ValueError("num_tosses must be a positive integer")

    # 只有明确给出 seed 时才重置伪随机数生成器。
    if seed is not None:
        random.seed(seed)

    # 按题意逐次采样并保存每一次结果。
    results = []
    for _ in range(num_tosses):
        results.append(random.choice(["Heads", "Tails"]))

    # Counter 统一完成频数统计；get(..., 0) 覆盖某一面从未出现的边界情形。
    counts = Counter(results)
    heads_count = counts.get("Heads", 0)
    tails_count = counts.get("Tails", 0)
    heads_ratio = heads_count / num_tosses
    tails_ratio = tails_count / num_tosses

    print(f"Heads: {heads_count} ({heads_ratio:.2%})")
    print(f"Tails: {tails_count} ({tails_ratio:.2%})")

    # 画等比例饼图，使面积能够直接反映两类结果的相对频数。
    plt.figure(figsize=(5, 5))
    plt.pie(
        [heads_count, tails_count],
        labels=["Heads", "Tails"],
        autopct="%1.1f%%",
        colors=["#4C78A8", "#F2CF5B"],
        startangle=90,
    )
    plt.title(f"Coin Toss Results (n={num_tosses})")
    plt.axis("equal")
    plt.show()


# Notebook 中依次执行下面两次调用，用于比较不固定与固定随机种子的差异。
coin_toss_simulation(100)
coin_toss_simulation(100, seed=42)
