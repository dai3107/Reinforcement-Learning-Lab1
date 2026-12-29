"""Thu thập các mẫu chuyển trạng thái từ CartPole-v1."""
from pathlib import Path
import argparse

import gymnasium as gym
import numpy as np

from discretizer import encode_state

ENV_ID = "CartPole-v1"
RANDOM_RATE = 0.30  # Xác suất bốc thăm hành động trong nhóm bổ sung.
LOOKAHEAD = 0.10   # Giây, dùng để dự đoán góc nếu vận tốc góc giữ nguyên.
FIELDS = ("s_idx", "a", "r", "s_next_idx", "terminated")
RAW_TYPES = {
    "episode": np.int32, "step": np.int16, "guided": np.bool_,
    "obs": np.float32, "next_obs": np.float32, "truncated": np.bool_,
    "s_idx": np.int32, "a": np.int8, "r": np.float32,
    "s_next_idx": np.int32, "terminated": np.bool_,
}


def choose_action(obs, rng, guided):
    """Lô đầu bốc thăm đều. Lô sau thường đẩy về phía gậy sắp nghiêng."""
    if not guided or rng.random() < RANDOM_RATE:
        return int(rng.integers(2))
    return int(obs[2] + LOOKAHEAD * obs[3] > 0)


def collect(random_episodes=10_000, guided_episodes=500, seed=42):
    """Mỗi episode có seed reset riêng. RNG hành động không phụ thuộc RNG môi trường."""
    if min(random_episodes, guided_episodes, seed) < 0 or random_episodes + guided_episodes == 0:
        raise ValueError("Cần seed và số lượt không âm, tổng số lượt phải dương.")
    data = {key: [] for key in RAW_TYPES}
    env = gym.make(ENV_ID)
    rng = np.random.default_rng(seed)
    try:
        for episode in range(random_episodes + guided_episodes):
            guided = episode >= random_episodes
            obs, _ = env.reset(seed=seed + episode)
            state = encode_state(obs)
            step = 0
            while True:
                action = choose_action(obs, rng, guided)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                next_state = encode_state(next_obs)
                step += 1
                # Lưu cả bước cuối trước khi reset. Mã sau có thể trùng mã chưa ngã.
                row = dict(episode=episode, step=step, guided=guided,
                           obs=obs.copy(), next_obs=next_obs.copy(), truncated=truncated,
                           s_idx=state, a=action, r=reward,
                           s_next_idx=next_state, terminated=terminated)
                for name, value in row.items():
                    data[name].append(value)
                if terminated or truncated:
                    break
                obs, state = next_obs, next_state
    finally:
        env.close()
    return {key: np.asarray(data[key], dtype=dtype) for key, dtype in RAW_TYPES.items()}


def save_raw(folder, random_episodes, guided_episodes, seed):
    """Giữ cả quan sát liên tục để kiểm tra lại mã trạng thái."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "transitions_raw.npz"
    raw = collect(random_episodes, guided_episodes, seed)
    np.savez_compressed(path, **raw, seed=seed, random_episodes=random_episodes,
                        guided_episodes=guided_episodes, random_rate=RANDOM_RATE,
                        lookahead=LOOKAHEAD, gym_version=gym.__version__,
                        numpy_version=np.__version__, env_id=ENV_ID)
    print(f"{path.name} — {len(raw['a'])} bước, {random_episodes + guided_episodes} lượt.")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-episodes", type=int, default=10_000)
    parser.add_argument("--guided-episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/cartpole"))
    args = parser.parse_args()
    save_raw(args.out, args.random_episodes, args.guided_episodes, args.seed)
