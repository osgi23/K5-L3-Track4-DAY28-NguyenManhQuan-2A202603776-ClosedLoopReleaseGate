# Phản tư và khai báo sử dụng AI · Lab Day 28 (Buổi 13)

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Antigravity (trợ lý AI tích hợp trong môi trường phát triển).
- Mục đích sử dụng: Kiểm tra tương thích môi trường (`VIN_env` so với `uv`/`.venv`), giải thích yêu cầu từng checkpoint và hợp đồng hàm trong `starter/*.py`, hỗ trợ cài đặt và rà soát ca biên cho 5 tệp `starter/`, viết hai kịch bản mở rộng `stretch/cluster_bootstrap.py` và `stretch/cem_hunter.py`, và kiểm tra chéo số liệu trước khi tổng hợp báo cáo.

## 2. Kiểm chứng độc lập

- **Kiểm chứng môi trường & dữ liệu:** Tự kiểm tra `VIN_env` cho thấy đang chạy Python `3.10.22`, `numpy 2.2.6`, `pytest 9.2.0` (không đạt `run.py preflight` và `tests/test_env.py`), từ đó chuyển sang cài `.venv` sạch qua `uv sync --locked` (Python `3.12.16`, `numpy 2.4.6`, `matplotlib 3.11.2`, `pytest 8.4.2`) và xác nhận 8/8 mục `preflight` đạt.
- **Kiểm chứng bằng kiểm thử đơn vị và bài chấm tự động:** Chạy đầy đủ `run.py check CP0` đến `CP5`, `run.py test` (26/26 test đạt), `run.py all` (5/5 mốc đạt, kiểm tra dấu vân tay `FROZEN.sha256` không có vi phạm) và `evaluate.py` đạt `70.0/70.0` điểm xem trước trên hai bộ fixture `P1, P2`.
- **Kiểm chứng độc lập ngoài phân phối cho `safe_policy_action` và dự đoán số liệu:**
  - Tự xây dựng 6 bộ kịch bản khắc nghiệt mô phỏng Release Pack (đường ướt giảm hiệu lực phanh `0,50–0,72`, độ trễ cao `0,20–0,35 s`, nhiễu khoảng cách kèm rớt khung `25–45 %`, người đi bộ dừng đột ngột, hành lang dài `15–17,5 m` kết hợp) để xác minh `safe_policy_action` đạt `0 %` va chạm và điểm tiến độ `0,96–1,00` chứ không chỉ khớp bộ mẫu `P1, P2`.
  - Đối chiếu số liệu thật từ `results/cp2_open_vs_closed.json` phát hiện dự đoán ban đầu ở câu 5 (cho rằng `PercMLP_plus` sẽ có ADE vòng hở kém hơn `PercMLP`) bị ngược so với thực đo (`0,5797 m` so với `0,8695 m`) và đã phân tích lại từ giới hạn trần phanh `-0,68 m/s²` trong `lib/sim.py`.
