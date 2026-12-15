# Báo cáo Phần mở rộng (Stretch ST1 & ST2) · Lab Day 28 (`t4d28`)

- **MSHV:** 2A202603776
- **Họ và tên:** Nguyễn Mạnh Quân

---

## ST1 (+5 điểm) · Khoảng tin cậy Scene-Cluster Bootstrap so với Episode Bootstrap

- **Mã nguồn:** `stretch/cluster_bootstrap.py` (tái sử dụng `starter.diagnosis.scene_cluster_bootstrap_ci` và `wilson_interval`).
- **Lệnh chạy lại:** `.venv\Scripts\python stretch/cluster_bootstrap.py`

### Kết quả đo trên 60 kịch bản (15 cụm cảnh `cluster_id`) của MSHV `2A202603776` (`n_boot = 2000`, `seed = 13`)

| Cấu hình / Tập thử | Tỷ lệ đạt | ICC nội cụm | Wilson 95 % (độ rộng) | Episode Bootstrap 95 % (độ rộng) | Scene-Cluster Bootstrap 95 % (độ rộng) | Tỷ lệ độ rộng (Cluster / Episode) |
|---|---:|---:|---|---|---|---:|
| `v1` (`SafeRule + det-v1`) | 85,0 % | 0,0153 | `[0,7389; 0,9190]` (0,1802) | `[0,7500; 0,9333]` (0,1833) | `[0,7500; 0,9333]` (0,1833) | 1,00× |
| `v2_monolith` (`PercMLP + det-v2`) | 13,3 % | 0,1558 | `[0,0691; 0,2417]` (0,1725) | `[0,0500; 0,2333]` (0,1833) | `[0,0333; 0,2500]` (0,2167) | **1,18×** |
| `v2_staged_patch` (`PercMLP_plus + det-v2_patched`) | 98,3 % | 0,0000 | `[0,9114; 0,9971]` (0,0856) | `[0,9500; 1,0000]` (0,0500) | `[0,9500; 1,0000]` (0,0500) | 1,00× |
| Đối chứng tương quan cao (15 cảnh × 4 khung, 12/15 cảnh đạt trọn) | 80,0 % | 1,0000 | `[0,6822; 0,8817]` (0,1995) | `[0,7000; 0,9000]` (0,2000) | `[0,6000; 1,0000]` (0,4000) | **2,00×** |

### Nhận xét thống kê

1. **Khi tương quan nội cụm lớn (`ICC > 0`), giả định độc lập gây ảo giác tự tin quá mức:** Trên `v2_monolith` (`ICC = 0,1558`), khoảng tin cậy Scene-Cluster Bootstrap rộng hơn `1,18×` so với Episode Bootstrap và kéo cận dưới xuống `0,0333` (so với `0,0500` của episode bootstrap và `0,0691` của Wilson). Trên trường hợp đối chứng tương quan tuyệt đối (`ICC = 1,0`, mỗi đoạn phố 4 cửa sổ cùng đạt hoặc cùng trượt), cỡ mẫu hiệu dụng thực tế là $C = 15$ cụm chứ không phải $N = 60$ khung, nên độ rộng tăng đúng $\sqrt{4} = 2,00\times$ (`0,4000` so với `0,2000`).
2. **Khi tỷ lệ thành công sát biên 100 % (`v2_staged_patch`: 59/60):** Vì chỉ có duy nhất 1 lượt trượt trong 1 cụm, cả episode bootstrap lẫn cluster bootstrap đều rơi vào vùng rời rạc `[0,95; 1,00]` (hẹp hơn Wilson `[0,9114; 0,9971]`). Do đó trong thực tế nên báo song song cả Wilson CI (xử lý tốt ca biên gần 0 % / 100 %) và Scene-Cluster Bootstrap (phản ánh tương quan theo cụm cảnh).

---

## ST2 (+5 điểm) · Săn biên va chạm hiếm bằng Cross-Entropy Method (CEM)

- **Mã nguồn:** `stretch/cem_hunter.py`
- **Lệnh chạy lại:** `.venv\Scripts\python stretch/cem_hunter.py`
- **Thiết lập:** Săn tổ hợp `(v_init, gap_cut, extra_delay_s)` làm `PercMLP_plus` va chạm hoặc có `min_ttc < 0,4 s` với ngân sách cố định **120 lượt gọi** `lib.sim.run_episode` (CEM: 6 vòng × 20 mẫu, `elite_frac = 0,25`, đối chiếu với Uniform Monte Carlo 120 mẫu cùng hạt giống `seed = 28`).

### Kết quả so sánh CEM và Monte Carlo ngẫu nhiên đều

| Miền tìm kiếm `(v_init, gap_cut, extra_delay_s)` | Phương pháp | Tổng ca nguy hiểm (`crash` hoặc `min_ttc < 0,4 s`) | Số va chạm thực | Tỷ lệ phát hiện (CEM / MC) | Ca tệ nhất tìm được `(v_init, gap_cut, extra_delay_s) → min_ttc` |
|---|---|---:|---:|---:|---|
| Dải trễ chuẩn: `[1,4; 2,2] × [1,2; 3,4] × [0,0; 0,25]` | **CEM** | **31 / 120** | 0 | **5,17×** | `(1,769 m/s; 1,200 m; 0,240 s) → min_ttc = 0,1651 s` |
| Dải trễ chuẩn: `[1,4; 2,2] × [1,2; 3,4] × [0,0; 0,25]` | Monte Carlo | 6 / 120 | 0 | 1,00× | `(1,844 m/s; 1,275 m; 0,238 s) → min_ttc = 0,2792 s` |
| Dải trễ mở rộng: `[1,4; 2,2] × [1,2; 3,4] × [0,0; 0,80]` | **CEM** | **105 / 120** | **82** | **3,09×** (va chạm: **4,56×**) | `(1,400 m/s; 1,200 m; 0,502 s) → VA CHẠM (0,0 s)` |
| Dải trễ mở rộng: `[1,4; 2,2] × [1,2; 3,4] × [0,0; 0,80]` | Monte Carlo | 34 / 120 | 18 | 1,00× | `(1,492 m/s; 1,306 m; 0,741 s) → VA CHẠM (0,0 s)` |

### Phân tích trung thực về trục độ trễ và biên thất bại

1. **Ở dải trễ nhỏ (`extra_delay_s ≤ 0,25 s`):** Đúng như cảnh báo ở `BENCHMARK.md` và `docs/STRETCH.md`, `PercMLP_plus` vẫn đạt **0 va chạm** ngay cả khi `gap_cut` hạ xuống `1,20 m`. Tuy nhiên CEM phát hiện được vùng cận va chạm (`min_ttc` tụt xuống `0,165 s`) hiệu quả gấp **5,17 lần** Monte Carlo (31 ca so với 6 ca) bằng cách tự động hội tụ phân phối về biên nguy hiểm `gap_cut ≈ 1,23 m`, `v_init ≈ 1,87 m/s`, `extra_delay_s ≈ 0,225 s`.
2. **Khi mở rộng dải trễ lên `0,0–0,80 s`:** Khi `extra_delay_s` vượt ngưỡng `~0,4–0,5 s`, biên an toàn bị phá vỡ và va chạm xảy ra hàng loạt. Với cùng 120 lượt mô phỏng, CEM nhanh chóng khóa vào vùng va chạm (`82/120` va chạm so với `18/120` của Monte Carlo — hiệu suất săn va chạm gấp **4,56 lần**), cho thấy giá trị thực tế của adaptive importance sampling khi cần tìm lỗi hiếm trên miền tham số nhiều chiều mà không đủ ngân sách quét lưới dày.
