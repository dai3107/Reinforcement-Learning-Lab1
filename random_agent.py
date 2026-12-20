"""
Lab 1 - Câu 3: Tạo Random Agent & Quy trình RL
Sử dụng 2 môi trường: CartPole-v1 và MountainCar-v0

Chức năng:
- Cài đặt RandomAgent chọn hành động ngẫu nhiên từ action_space
- Chạy quy trình tương tác Agent - Environment (RL loop) >= 100 episodes
- Thống kê kết quả (reward trung bình, độ lệch chuẩn, min/max, xu hướng theo thời gian)
- Vẽ và lưu biểu đồ Learning Curve (reward từng episode, trung bình trượt, trung bình tích lũy)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Any

import gymnasium as gym
import matplotlib
import numpy as np


class RandomAgent:
    """Agent chọn hành động hoàn toàn ngẫu nhiên, không học từ kinh nghiệm."""

    def __init__(self, action_space: gym.Space, seed: int | None = None) -> None:
        self.action_space = action_space
        if seed is not None:
            self.action_space.seed(seed)

    def select_action(self, observation: np.ndarray) -> Any:
        """Chọn một hành động ngẫu nhiên hợp lệ (bỏ qua observation)."""
        _ = observation
        return self.action_space.sample()


def run_random_agent(
    env_id: str,
    num_episodes: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Chạy quy trình RL chuẩn với Random Agent trên môi trường Gymnasium."""
    env = gym.make(env_id)
    agent = RandomAgent(env.action_space, seed=seed)

    episode_rewards: List[float] = []
    episode_lengths: List[int] = []
    success_count = 0

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            # 1. Agent quan sát state và chọn action
            action = agent.select_action(obs)
            # 2. Environment thực thi action, trả về next_state, reward, terminated, truncated
            next_obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            steps += 1
            obs = next_obs
            done = terminated or truncated

            if done:
                # CartPole: đạt mục tiêu nếu trụ hết 500 bước (truncated=True, terminated=False)
                # MountainCar: đạt mục tiêu nếu lên đỉnh cờ trước 200 bước (terminated=True)
                if env_id.startswith("CartPole") and truncated and not terminated:
                    success_count += 1
                elif env_id.startswith("MountainCar") and terminated:
                    success_count += 1

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)

    env.close()

    rewards_arr = np.array(episode_rewards, dtype=np.float64)
    episodes_idx = np.arange(1, num_episodes + 1, dtype=np.float64)
    # Hệ số góc hồi quy tuyến tính để kiểm tra xu hướng tăng/giảm theo episode
    slope = float(np.polyfit(episodes_idx, rewards_arr, 1)[0])
    half = num_episodes // 2

    return {
        "env_id": env_id,
        "num_episodes": num_episodes,
        "rewards": rewards_arr,
        "lengths": np.array(episode_lengths, dtype=np.int64),
        "mean_reward": float(np.mean(rewards_arr)),
        "std_reward": float(np.std(rewards_arr)),
        "min_reward": float(np.min(rewards_arr)),
        "max_reward": float(np.max(rewards_arr)),
        "first_half_mean": float(np.mean(rewards_arr[:half])),
        "second_half_mean": float(np.mean(rewards_arr[half:])),
        "trend_slope": slope,
        "success_count": success_count,
    }


def compute_moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Tính trung bình trượt (moving average) với kích thước cửa sổ window."""
    if window <= 1:
        return values.copy()
    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    # Với các điểm đầu chưa đủ window, lấy trung bình tích lũy
    ma = np.empty_like(values, dtype=np.float64)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        ma[i] = (cumsum[i + 1] - cumsum[start]) / (i - start + 1)
    return ma


def plot_learning_curves(
    results: List[Dict[str, Any]],
    output_path: Path,
    window: int = 20,
    show: bool = False,
) -> None:
    """Vẽ biểu đồ Learning Curve (reward từng episode, trung bình trượt, trung bình tích lũy)."""
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results), figsize=(14, 5.5), dpi=150)
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        rewards = res["rewards"]
        episodes = np.arange(1, len(rewards) + 1)
        cumulative_avg = np.cumsum(rewards) / episodes
        moving_avg = compute_moving_average(rewards, window=window)
        mean_val = res["mean_reward"]

        ax.plot(
            episodes,
            rewards,
            color="#90CAF9",
            alpha=0.65,
            linewidth=1.0,
            label="Reward mỗi episode",
        )
        ax.plot(
            episodes,
            moving_avg,
            color="#1565C0",
            linewidth=2.0,
            label=f"Trung bình trượt ({window} episodes)",
        )
        ax.plot(
            episodes,
            cumulative_avg,
            color="#E65100",
            linewidth=2.0,
            linestyle="-.",
            label="Reward trung bình tích lũy",
        )
        ax.axhline(
            mean_val,
            color="#2E7D32",
            linestyle="--",
            linewidth=1.5,
            label=f"Trung bình tổng: {mean_val:.2f}",
        )

        ax.set_title(
            f"Random Agent Learning Curve - {res['env_id']}\n"
            f"({res['num_episodes']} episodes | Mean = {mean_val:.2f} ± {res['std_reward']:.2f})",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Episode", fontsize=10)
        ax.set_ylabel("Total Reward", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", fontsize=8.5)

        if res["env_id"].startswith("MountainCar"):
            # Đặt trục y hợp lý khi toàn bộ reward đều quanh -200
            y_min = min(res["min_reward"] - 10, -210)
            y_max = max(res["max_reward"] + 10, -180)
            ax.set_ylim(y_min, y_max)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    print(f"\nĐã lưu biểu đồ Learning Curve tại: {output_path}")

    if show:
        plt.show()
    plt.close(fig)


def print_summary(results: List[Dict[str, Any]]) -> None:
    """In bảng thống kê kết quả chạy Random Agent."""
    print("=" * 72)
    print("KẾT QUẢ THỰC NGHIỆM RANDOM AGENT")
    print("=" * 72)
    for res in results:
        half = res["num_episodes"] // 2
        print(f"\nMôi trường: {res['env_id']} ({res['num_episodes']} episodes)")
        print(f"  - Reward trung bình     : {res['mean_reward']:.2f} ± {res['std_reward']:.2f}")
        print(f"  - Reward nhỏ nhất / lớn nhất: {res['min_reward']:.2f} / {res['max_reward']:.2f}")
        print(f"  - TB {half} episodes đầu   : {res['first_half_mean']:.2f}")
        print(f"  - TB {half} episodes sau   : {res['second_half_mean']:.2f}")
        print(f"  - Độ dốc xu hướng (slope): {res['trend_slope']:+.4f} reward/episode")
        print(f"  - Số lần đạt mục tiêu   : {res['success_count']}/{res['num_episodes']}")
    print("\n" + "=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lab 1 - Câu 3: Random Agent trên CartPole-v1 và MountainCar-v0"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=200,
        help="Số lượng episodes chạy cho mỗi môi trường (mặc định: 200, yêu cầu >= 100)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=20,
        help="Kích thước cửa sổ trung bình trượt (mặc định: 20)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed để tái lập kết quả (mặc định: 42)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/random_agent_learning_curves.png",
        help="Đường dẫn lưu biểu đồ learning curve",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Hiển thị cửa sổ biểu đồ matplotlib sau khi lưu",
    )
    args = parser.parse_args()

    if args.episodes < 100:
        raise ValueError("Yêu cầu Lab 1 là chạy tối thiểu 100 episodes (--episodes >= 100).")

    envs = ["CartPole-v1", "MountainCar-v0"]
    results = [
        run_random_agent(env_id=env_id, num_episodes=args.episodes, seed=args.seed)
        for env_id in envs
    ]

    print_summary(results)
    plot_learning_curves(
        results=results,
        output_path=Path(args.output),
        window=args.window,
        show=args.show,
    )


if __name__ == "__main__":
    main()
