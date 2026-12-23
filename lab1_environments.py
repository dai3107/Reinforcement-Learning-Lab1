import math
import sys
import gymnasium as gym
import numpy as np
import matplotlib

# Đảm bảo hiển thị tiếng Việt UTF-8 trên Windows terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def inspect_environment(env_id: str, seed: int = 42) -> None:
    """Khởi tạo và in thông tin observation space, action space, reward,
    và điều kiện kết thúc episode của môi trường Gymnasium."""
    print("=" * 70)
    print(f"MÔI TRƯỜNG: {env_id}")
    print("=" * 70)

    # 1. Khởi tạo môi trường
    env = gym.make(env_id)
    observation, info = env.reset(seed=seed)

    # 2. In ra Observation space
    obs_space = env.observation_space
    print("\n[1] Observation space:")
    print(f"  - Space       : {obs_space}")
    print(f"  - Type        : {type(obs_space).__name__}")
    print(f"  - Shape       : {obs_space.shape}")
    print(f"  - Dtype       : {obs_space.dtype}")
    print(f"  - Low         : {obs_space.low}")
    print(f"  - High        : {obs_space.high}")
    print(f"  - Obs ban đầu : {observation}")

    # 3. In ra Action space
    act_space = env.action_space
    print("\n[2] Action space:")
    print(f"  - Space       : {act_space}")
    print(f"  - Type        : {type(act_space).__name__}")
    if hasattr(act_space, "n"):
        print(f"  - Số action   : {act_space.n} (các giá trị: {list(range(act_space.n))})")
    print(f"  - Action mẫu  : {act_space.sample()}")

    # 4. Chạy thử 1 episode với hành động ngẫu nhiên để quan sát reward và kết thúc episode
    env.action_space.seed(seed)
    observation, info = env.reset(seed=seed)

    rewards = []
    step_count = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        step_count += 1

    # In ra thông tin Reward
    print("\n[3] Reward (qua 1 episode chạy thử):")
    print(f"  - Reward bước đầu tiên  : {rewards[0]}")
    print(f"  - Các giá trị reward    : {sorted(set(rewards))}")
    print(f"  - Tổng reward episode   : {sum(rewards):.2f}")
    print(f"  - Reward threshold      : {env.spec.reward_threshold}")

    # 5. In ra Điều kiện kết thúc episode
    base_env = env.unwrapped
    print("\n[4] Điều kiện kết thúc episode:")
    print(f"  - Max episode steps (truncated) : {env.spec.max_episode_steps}")

    if hasattr(base_env, "x_threshold") and hasattr(base_env, "theta_threshold_radians"):
        angle_deg = math.degrees(base_env.theta_threshold_radians)
        print(
            f"  - Ngưỡng kết thúc (terminated)  : "
            f"|x| > {base_env.x_threshold} hoặc "
            f"|theta| > {base_env.theta_threshold_radians:.4f} rad (~{angle_deg:.1f}°)"
        )
    elif hasattr(base_env, "goal_position") and hasattr(base_env, "goal_velocity"):
        print(
            f"  - Ngưỡng kết thúc (terminated)  : "
            f"position >= {base_env.goal_position} và "
            f"velocity >= {base_env.goal_velocity}"
        )

    print(f"  - Kết quả episode chạy thử      :")
    print(f"      + Số bước đã chạy : {step_count}")
    print(f"      + terminated      : {terminated}")
    print(f"      + truncated       : {truncated}")
    print(f"      + Obs cuối cùng   : {np.round(observation, 4)}")

    env.close()
    print()


def main() -> None:
    print("Phiên bản thư viện đã cài đặt:")
    print(f"  - gymnasium  : {gym.__version__}")
    print(f"  - numpy      : {np.__version__}")
    print(f"  - matplotlib : {matplotlib.__version__}\n")

    for env_id in ("CartPole-v1", "MountainCar-v0"):
        inspect_environment(env_id)


if __name__ == "__main__":
    main()
