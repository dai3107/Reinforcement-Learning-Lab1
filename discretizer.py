import numpy as np

# ===== QUY ƯỚC CHUNG CỦA NHÓM (chuẩn state_idx) =====
N_BINS = (10, 10, 10, 10)          # số ô cho mỗi chiều [x, x_dot, theta, theta_dot]
BOUNDS = [(-2.4, 2.4),             # x: ngoài ±2.4 là thua rồi
          (-3.0, 3.0),             # x_dot: vốn là ±inf → phải tự cắt (clip)
          (-0.21, 0.21),           # theta: ±12° ≈ ±0.21 rad là thua
          (-3.5, 3.5)]             # theta_dot: vốn là ±inf → tự cắt
N_STATES = int(np.prod(N_BINS))    # 10*10*10*10 = 10.000 trạng thái

# Ranh giới bên trong của mỗi chiều: 10 ô thì có 9 đường cắt
EDGES = [np.linspace(lo, hi, n + 1)[1:-1] for (lo, hi), n in zip(BOUNDS, N_BINS)]


def obs_to_bins(obs):
    """Đổi obs liên tục (4 số thực) thành 4 chỉ số ô, mỗi chỉ số từ 0 đến n-1."""
    return tuple(int(np.digitize(v, e)) for v, e in zip(obs, EDGES))


def encode_state(obs):
    """obs -> state_idx (số nguyên 0 .. N_STATES-1). Giống đổi số sang hệ cơ số 10."""
    return int(np.ravel_multi_index(obs_to_bins(obs), N_BINS))


def decode_state(idx):
    """state_idx -> 4 chỉ số ô (dùng để kiểm tra ngược)."""
    return tuple(int(i) for i in np.unravel_index(idx, N_BINS))


if __name__ == "__main__":
    import gymnasium as gym

    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=42)
    print("obs        :", obs)
    print("bins       :", obs_to_bins(obs))
    print("state_idx  :", encode_state(obs))
    print("decode lại :", decode_state(encode_state(obs)))

    # Kiểm tra: chạy ngẫu nhiên 10.000 bước, mọi state_idx phải nằm trong [0, 9999]
    idxs = []
    for _ in range(10000):
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        idxs.append(encode_state(obs))
        if term or trunc:
            obs, _ = env.reset()
    env.close()
    print("min/max idx:", min(idxs), max(idxs), "| số state đã thăm:", len(set(idxs)), "/", N_STATES)