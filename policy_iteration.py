"""
Code viết đơn giản, dễ đọc, bám sát đúng công thức Bellman ở Chương 2:
- Policy Evaluation: tính V(s) cho chính sách hiện tại
- Policy Improvement: chọn lại hành động tốt nhất ở mỗi trạng thái
- Policy Iteration: lặp 2 bước trên cho đến khi chính sách không còn thay đổi

Quy ước đầu vào:
- P_hat[s][a] = {s_next: xác_suất}
- R_hat[s][a] = reward trung bình
- TERMINAL_STATE = n_states (trạng thái kết thúc luôn có V = 0)
"""

import time
import numpy as np


def policy_evaluation(policy, P_hat, R_hat, V_init, n_states, gamma=0.99, theta=1e-4, max_eval_iters=1000):
    """Bước 1: Đánh giá chính sách hiện tại (tính giá trị V cho từng trạng thái)."""
    V = V_init.copy()
    V[n_states] = 0.0  # Trạng thái kết thúc (ngã) luôn có giá trị tương lai = 0

    states = list(P_hat.keys())
    eval_iters = 0
    final_delta = 0.0

    for _ in range(max_eval_iters):
        eval_iters += 1
        delta = 0.0
        V_new = V.copy()

        for s in states:
            a = int(policy[s])  # Hành động hiện tại của trạng thái s
            if a not in P_hat[s]:
                continue

            r = R_hat[s][a]
            v_s = 0.0
            # Công thức Bellman Expectation: V(s) = tổng P(s'|s,a) * [r + gamma * V(s')]
            for s_next, prob in P_hat[s][a].items():
                v_s += prob * (r + gamma * V[s_next])

            # Theo dõi mức thay đổi lớn nhất để biết đã hội tụ chưa
            diff = abs(v_s - V[s])
            if diff > delta:
                delta = diff

            V_new[s] = v_s

        V = V_new
        final_delta = delta

        # Nếu V thay đổi rất nhỏ (< theta) thì dừng đánh giá
        if delta < theta:
            break

    return V, eval_iters, final_delta


def policy_improvement(V, policy, P_hat, R_hat, gamma=0.99):
    """Bước 2: Cải thiện chính sách bằng cách chọn hành động có Q(s, a) lớn nhất."""
    new_policy = policy.copy()
    num_changes = 0

    for s in P_hat.keys():
        old_a = int(policy[s])
        best_a = old_a
        best_q = -np.inf

        # Thử từng hành động a có dữ liệu ở trạng thái s
        for a in P_hat[s].keys():
            r = R_hat[s][a]
            q = 0.0
            for s_next, prob in P_hat[s][a].items():
                q += prob * (r + gamma * V[s_next])

            if q > best_q:
                best_q = q
                best_a = int(a)

        new_policy[s] = best_a
        if best_a != old_a:
            num_changes += 1

    return new_policy, num_changes


def policy_iteration(
    P_hat,
    R_hat,
    n_states,
    n_actions=2,
    gamma=0.99,
    theta=1e-4,
    max_eval_iters=1000,
    max_policy_iters=100,
):
    """Lặp Policy Evaluation và Policy Improvement cho đến khi policy ổn định."""
    states = list(P_hat.keys())

    # Khởi tạo mảng giá trị V (thêm 1 ô cuối cho TERMINAL_STATE) và mảng policy
    V = np.zeros(n_states + 1)
    policy = np.zeros(n_states, dtype=int)

    # Khởi tạo hành động ban đầu hợp lệ cho các trạng thái đã thăm
    for s in states:
        first_action = list(P_hat[s].keys())[0]
        policy[s] = int(first_action)

    eval_iters_per_step = []
    final_deltas_per_step = []
    policy_changes_per_step = []
    step_times_sec = []
    converged = False

    start_time = time.time()

    for _ in range(max_policy_iters):
        t_step = time.time()

        # Bước 1: Đánh giá chính sách hiện tại
        V, eval_iters, final_delta = policy_evaluation(
            policy, P_hat, R_hat, V, n_states, gamma, theta, max_eval_iters
        )

        # Bước 2: Cải thiện chính sách
        policy, num_changes = policy_improvement(V, policy, P_hat, R_hat, gamma)

        # Lưu lại lịch sử để in log và vẽ biểu đồ
        eval_iters_per_step.append(eval_iters)
        final_deltas_per_step.append(final_delta)
        policy_changes_per_step.append(num_changes)
        step_times_sec.append(time.time() - t_step)

        # Nếu không còn trạng thái nào đổi hành động -> đã hội tụ
        if num_changes == 0:
            converged = True
            break

    elapsed_sec = time.time() - start_time

    # Bộ nhớ của 2 mảng chính V và policy (đơn vị KB)
    array_mem_kb = (V.nbytes + policy.nbytes) / 1024

    # Tính trung bình và lớn nhất của V trên các trạng thái đã thăm
    v_visited = [V[s] for s in states]
    mean_v = float(np.mean(v_visited)) if len(v_visited) > 0 else 0.0
    max_v = float(np.max(v_visited)) if len(v_visited) > 0 else 0.0

    history = {
        "algorithm": "Policy Iteration",
        "n_states": n_states,
        "n_actions": n_actions,
        "visited_states": len(states),
        "gamma": gamma,
        "theta": theta,
        "outer_iters": len(policy_changes_per_step),
        "total_eval_iters": sum(eval_iters_per_step),
        "eval_iters_per_step": eval_iters_per_step,
        "final_deltas_per_step": final_deltas_per_step,
        "policy_changes_per_step": policy_changes_per_step,
        "step_times_sec": step_times_sec,
        "elapsed_sec": elapsed_sec,
        "array_mem_kb": array_mem_kb,
        "converged": converged,
        "mean_v_visited": mean_v,
        "max_v_visited": max_v,
    }
    return V, policy, history


def print_convergence_log(history):
    """In bảng log hội tụ của Policy Iteration dễ nhìn."""
    print("LOG HỘI TỤ POLICY ITERATION")
    print("Số trạng thái đã thăm :", history["visited_states"], "/", history["n_states"])
    print("Tham số               : gamma =", history["gamma"], ", theta =", history["theta"])
    print("Đã hội tụ             :", history["converged"])
    print("Số vòng lặp outer     :", history["outer_iters"])
    print("Tổng vòng eval inner  :", history["total_eval_iters"])
    print("Thời gian chạy        :", round(history["elapsed_sec"], 4), "giây")
    print("Bộ nhớ mảng V + policy:", round(history["array_mem_kb"], 2), "KB")
    print("Mean V / Max V        :", round(history["mean_v_visited"], 2), "/", round(history["max_v_visited"], 2))
    print()
    print("Outer | Eval Iters |  Final Delta | Policy Changes | Time (s)")
    print("-" * 62)

    for i in range(history["outer_iters"]):
        outer = i + 1
        ei = history["eval_iters_per_step"][i]
        fd = history["final_deltas_per_step"][i]
        pc = history["policy_changes_per_step"][i]
        st = history["step_times_sec"][i]
        print(f"{outer:>5} | {ei:>10} | {fd:>12.6f} | {pc:>14} | {st:>8.4f}")
