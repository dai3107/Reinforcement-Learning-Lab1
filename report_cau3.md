# Lab 1 — Câu 3: Random Agent & Quy trình RL (`CartPole-v1` và `MountainCar-v0`)

## 1. Thiết lập thực nghiệm

- **Mã nguồn**: `random_agent.py`
- **Số episodes**: `200` episodes cho mỗi môi trường (đáp ứng yêu cầu $\ge 100$ episodes)
- **Random seed**: `42`
- **Quy trình RL (Agent–Environment Loop)**:
  1. Khởi tạo trạng thái ban đầu: `obs, info = env.reset()`
  2. Ở mỗi bước thời gian $t$:
     - Agent chọn hành động ngẫu nhiên: `action = env.action_space.sample()` (bỏ qua `obs`)
     - Môi trường chuyển trạng thái và trả về `(next_obs, reward, terminated, truncated, info) = env.step(action)`
     - Cộng dồn `total_reward += reward`
  3. Kết thúc episode khi `terminated` hoặc `truncated` là `True`.

---

## 2. Kết quả thực nghiệm & Learning Curve

| Môi trường | Số episodes | Reward trung bình | Độ lệch chuẩn | Min / Max | TB 100 ep đầu | TB 100 ep sau | Độ dốc xu hướng | Số lần đạt mục tiêu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CartPole-v1** | 200 | **23.77** | 14.05 | 9.00 / 91.00 | 25.22 | 22.31 | `-0.0267` | 0 / 200 |
| **MountainCar-v0** | 200 | **-200.00** | 0.00 | -200.00 / -200.00 | -200.00 | -200.00 | `0.0000` | 0 / 200 |

![Random Agent Learning Curves](results/random_agent_learning_curves.png)

---

## 3. Trả lời các câu hỏi

### 1) Reward trung bình của Random Agent là bao nhiêu?
- **CartPole-v1**: Reward trung bình là **23.77 ± 14.05** (dao động từ `9` đến `91`, trong khi mục tiêu tối đa là `500`). Điều này nghĩa là trung bình thanh cân bằng chỉ trụ được khoảng ~24 bước trước khi ngã.
- **MountainCar-v0**: Reward trung bình là **-200.00 ± 0.00** (mọi episode đều đạt đúng `-200`). Vì mỗi bước môi trường trừ `-1` và giới hạn tối đa là `200` bước, Random Agent **không một lần nào** (0/200) đưa xe lên được đỉnh cờ (`position >= 0.5`).

### 2) Có xu hướng tăng theo thời gian không?
- **Không.**
- Trên **CartPole-v1**, trung bình 100 episodes đầu là `25.22` còn 100 episodes sau là `22.31`, đường hồi quy có độ dốc gần bằng 0 (`-0.0267` reward/episode). Các điểm tăng đột biến (ví dụ lên 80–91) chỉ là ngẫu nhiên thuần túy, không phải do agent tiến bộ.
- Trên **MountainCar-v0**, đường reward phẳng tuyệt đối ở mức `-200` (độ dốc `0.0000`).
- **Nguyên nhân**: Random Agent không lưu trữ trải nghiệm, không có hàm giá trị hay tham số chính sách để cập nhật sau mỗi episode, nên phân phối chọn hành động ở episode thứ 200 hoàn toàn giống episode đầu tiên.

### 3) Random Agent có hội tụ không?
- **Không hội tụ về chính sách tối ưu (optimal policy).**
- Cần phân biệt hai khái niệm:
  - *Hội tụ về mặt thống kê của giá trị trung bình mẫu*: Đường **reward trung bình tích lũy** (đường màu cam trên biểu đồ) dần ổn định quanh kỳ vọng toán học của chính sách ngẫu nhiên (khoảng `~22–24` với CartPole và `-200` với MountainCar) theo Luật số lớn (Law of Large Numbers).
  - *Hội tụ của quá trình học RL*: **Không xảy ra**, vì Random Agent không có cơ chế học (learning) hay cải thiện chính sách (policy improvement). Bản thân reward từng episode vẫn nhiễu mạnh (CartPole) hoặc kẹt hoàn toàn ở mức tệ nhất (MountainCar).

### 4) Vì sao cần một policy học được (learned policy)?
- **Tối đa hóa tổng reward dài hạn**: Các bài toán RL đòi hỏi chuỗi hành động có chiến lược phụ thuộc vào trạng thái hiện tại $s_t$.
  - Trong **CartPole**, agent cần quan sát góc nghiêng và vận tốc góc của thanh để đẩy xe đúng hướng giữ thăng bằng (đạt tới `500` điểm thay vì `~24`).
  - Trong **MountainCar**, động cơ xe không đủ mạnh để leo thẳng lên dốc; agent phải học chiến lược **tạo đà** (lùi lên dốc trái rồi lao sang dốc phải) — một chuỗi hành động có tính phối hợp cao mà chọn ngẫu nhiên gần như không bao giờ thực hiện được trong 200 bước.
- **Tận dụng phản hồi (reward) và trạng thái (state)**: Policy học được $\pi(a \mid s)$ ánh xạ từ trạng thái sang hành động tối ưu dựa trên trải nghiệm đã thu thập (hoặc mô hình môi trường), giúp hiệu năng tăng dần theo thời gian, giảm phương sai và đạt mục tiêu ổn định.
