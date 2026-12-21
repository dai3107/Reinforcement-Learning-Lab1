# Lab 1 - Thu thập và kiểm tra dữ liệu CartPole-v1

Bộ dữ liệu gồm **440.511 bước chuyển hợp lệ** từ 10.500 lượt trên CartPole-v1 với seed 42. Lưới 10 × 10 × 10 × 10 mã hóa bốn đại lượng theo thứ tự vị trí xe, vận tốc xe, góc cột và vận tốc góc.

[Báo cáo](reports/cartpole_transitions.docx) · [Notebook thực nghiệm](cartpole_transitions.ipynb) · [Thống kê](data/cartpole/summary.json)

## Dữ liệu chuyển trạng thái

| Trường | Kiểu dữ liệu | Ý nghĩa |
|---|---|---|
| `s_idx` | int32 | Mã trước hành động, từ 0 đến 9.999 |
| `a` | int8 | 0 đẩy trái, 1 đẩy phải |
| `r` | float32 | Thưởng +1 ở mỗi bước, kể cả bước cuối |
| `s_next_idx` | int32 | Mã sau hành động, trước khi reset |
| `terminated` | bool | Xe hoặc cột vượt ngưỡng kết thúc |

[Dữ liệu gốc](data/cartpole/transitions_raw.npz) lưu thêm quan sát liên tục. [Dữ liệu đã kiểm tra](data/cartpole/transitions_clean.npz) gồm năm trường trên. [Thông tin từng bước](data/cartpole/row_info.npz) lưu vị trí dòng gốc, lượt, bước, nhóm lấy mẫu và cờ hết thời gian `truncated`.

## Độ phủ

| Nhóm | Số lượt | Số bước | Trạng thái nguồn | Cặp trạng thái–hành động |
|---|---:|---:|---:|---:|
| Ngẫu nhiên | 10.000 | 222.557 | 706 | 1.194 |
| Bổ sung | 500 | 217.954 | 984 | 1.559 |
| Gộp | 10.500 | 440.511 | 1.327 | 2.191 |

![Độ phủ trạng thái theo số bước của hai nhóm](data/cartpole/coverage.png)

**Nhận xét.** Trong cùng 217.954 bước đầu, nhóm bổ sung đi qua 984 trạng thái nguồn, nhiều hơn 282 trạng thái so với nhóm ngẫu nhiên. Khi gộp hai nhóm đầy đủ, độ phủ nguồn đạt 13,27%. Trong số 2.191 cặp đã gặp, 1.034 cặp chỉ có từ một đến bốn mẫu. Tần suất chuyển của các cặp này còn nhạy với từng quan sát.
