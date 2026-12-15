"""CP5 · Cổng phát hành tự động 6 quy tắc, kiểm định suy giảm độ trễ và thiết kế lá chắn an toàn."""
from __future__ import annotations

import numpy as np


def stress_degradation_drop(success_0ms: float, success_200ms: float) -> float:
    """Tính mức suy giảm tỷ lệ thành công khi tăng thêm 200 ms độ trễ toàn chuỗi.

    Giá trị DƯƠNG nghĩa là hệ thống bị tụt hiệu năng dưới áp lực độ trễ (ví dụ 0.90 -> 0.58 => drop = +0.32).
    """
    return float(success_0ms) - float(success_200ms)


def evaluate_release_gate(evidence: dict, thresholds: dict) -> dict:
    """Chấm một gói ứng viên qua cổng phát hành 6 quy tắc đã chốt trước khi đo.

    Các trường trong `evidence`:
        - `manifest_valid`          (bool)
        - `replay_within_tol`       (bool)
        - `frame_drop_rate`         (float)
        - `min_slice_delta`         (float, ví dụ -0.07 nghĩa là có lát cắt tụt 7 điểm %)
        - `closed_loop_wilson_low`  (float, cận dưới 95 % Wilson của tỷ lệ thành công vòng kín)
        - `reactive_grid_crash_rate`(float, tỷ lệ ô va chạm trên lưới kịch bản với tác nhân phản ứng)
        - `stress_200ms_success`    (float, tỷ lệ thành công vòng kín khi cộng thêm 200 ms độ trễ)

    Sáu quy tắc cần kiểm tra (theo đúng tên khoá):
        - `R1_replay_reproducible`: `manifest_valid and replay_within_tol`
        - `R2_realtime_latency`   : `frame_drop_rate <= thresholds["max_frame_drop_rate"]`
        - `R3_slice_non_regression`: `min_slice_delta >= -thresholds["max_slice_regression"]`
        - `R4_closed_loop_wilson` : `closed_loop_wilson_low >= thresholds["min_wilson_low"]`
        - `R5_scenario_grid_safety`: `reactive_grid_crash_rate <= thresholds["max_grid_crash_rate"]`
        - `R6_latency_robustness` : `stress_200ms_success >= thresholds["min_stress_200ms_success"]`

    Quy tắc ra quyết định `decision`:
        1. `"ROLLBACK"` (chặn khẩn cấp) nếu suy giảm nghiêm trọng:
           `min_slice_delta < thresholds["rollback_slice_delta"]` HOẶC
           `reactive_grid_crash_rate > thresholds["rollback_crash_rate"]`.
        2. `"PROMOTE"` nếu không rơi vào ROLLBACK và **cả 6 quy tắc đều True**.
        3. `"HOLD"` trong các trường hợp còn lại (giữ lại để bổ sung dữ liệu / chạy bóng).

    Trả về `{"passed_all": bool, "rules": dict[str, bool], "failed_rules": list[str], "decision": str}`.
    """
    rules = {
        "R1_replay_reproducible": bool(evidence["manifest_valid"]) and bool(evidence["replay_within_tol"]),
        "R2_realtime_latency": float(evidence["frame_drop_rate"]) <= float(thresholds["max_frame_drop_rate"]),
        "R3_slice_non_regression": float(evidence["min_slice_delta"]) >= -float(thresholds["max_slice_regression"]),
        "R4_closed_loop_wilson": float(evidence["closed_loop_wilson_low"]) >= float(thresholds["min_wilson_low"]),
        "R5_scenario_grid_safety": float(evidence["reactive_grid_crash_rate"]) <= float(thresholds["max_grid_crash_rate"]),
        "R6_latency_robustness": float(evidence["stress_200ms_success"]) >= float(thresholds["min_stress_200ms_success"]),
    }
    failed_rules = [k for k, ok in rules.items() if not ok]
    passed_all = len(failed_rules) == 0

    is_rollback = (
        float(evidence["min_slice_delta"]) < float(thresholds["rollback_slice_delta"])
        or float(evidence["reactive_grid_crash_rate"]) > float(thresholds["rollback_crash_rate"])
    )
    if is_rollback:
        decision = "ROLLBACK"
    elif passed_all:
        decision = "PROMOTE"
    else:
        decision = "HOLD"

    return {
        "passed_all": passed_all,
        "rules": rules,
        "failed_rules": failed_rules,
        "decision": decision,
    }


def choose_release_plan(candidate_reports: dict[str, dict]) -> dict:
    """Chọn phương án phát hành từ bảng kết quả cổng của các ứng viên.

    Mỗi mục `candidate_reports[name]` có dạng:
        `{"gate": <kết quả từ evaluate_release_gate>, "closed_loop_wilson_low": float}`.

    Quy tắc:
        - Nhóm đạt cổng (`promoted`): các ứng viên có `gate["decision"] == "PROMOTE"`.
        - Nếu có ít nhất 1 ứng viên đạt cổng: chọn ứng viên có `closed_loop_wilson_low` cao nhất
          (nếu bằng nhau trong 1e-12 thì ưu tiên theo thứ tự chữ cái tên ứng viên), đặt `action = "PROMOTE"`.
        - Nếu KHÔNG có ứng viên nào đạt cổng: giữ nguyên bản đang chạy `selected_candidate = "keep_v1"`,
          đặt `action = "HOLD_ALL"`.

    Trả về dict:
        `{"selected_candidate": str, "action": str, "promoted_candidates": list[str], "blocked_candidates": list[str]}`.
    """
    promoted = sorted(
        name for name, rep in candidate_reports.items() if rep["gate"]["decision"] == "PROMOTE"
    )
    blocked = sorted(
        name for name, rep in candidate_reports.items() if rep["gate"]["decision"] != "PROMOTE"
    )
    if promoted:
        max_w = max(float(candidate_reports[name]["closed_loop_wilson_low"]) for name in promoted)
        selected = min(
            name
            for name in promoted
            if abs(float(candidate_reports[name]["closed_loop_wilson_low"]) - max_w) <= 1e-12
        )
        action = "PROMOTE"
    else:
        selected = "keep_v1"
        action = "HOLD_ALL"

    return {
        "selected_candidate": selected,
        "action": action,
        "promoted_candidates": promoted,
        "blocked_candidates": blocked,
    }


def tune_safety_shield(tuning_scenarios: list[dict], run_episode_fn) -> dict:
    """Tinh chỉnh tham số lá chắn an toàn vòng kín `(shield_ttc_s, shield_brake)` bọc quanh `PercMLP` trên tập tuning.

    Mục tiêu thực chiến: `PercMLP` bị trần phanh yếu nên va chạm ở các ca cắt ngang sát.
    Thay vì bỏ hẳn `PercMLP`, hãy chọn cặp `(shield_ttc_s, shield_brake)` trên tập `tuning_scenarios`
    sao cho khi chạy `run_episode_fn("PercMLP", sc, follower_mode="reactive", shield_ttc_s=ttc, shield_brake=brk)`:
        1. Tỷ lệ va chạm (`collision_rate`) thấp nhất (lý tưởng = `0.0`).
        2. Trong các cặp đạt `collision_rate` nhỏ nhất, tối đa hoá điểm trung bình (`mean_score`, trong đó
           mỗi lượt không va chạm tính `progress * (0.8 ** near_misses) * (0.9 ** hard_brakes)` và va chạm = `0.0`)
           để tránh đặt `shield_ttc_s` quá lớn làm robot phanh gắt liên tục!

    Gợi ý không gian tìm kiếm: `shield_ttc_s` trong `[0.8, 1.1, 1.4, 1.8, 2.4]`, `shield_brake` trong `[1.6, 2.0, 2.3]`.
    Quy tắc hoà: nếu hai cặp có cùng `collision_rate` và cùng `mean_score` (chênh không quá `1e-9`), giữ cặp xuất hiện
    TRƯỚC khi duyệt lưới (vòng ngoài `shield_ttc_s` tăng dần, vòng trong `shield_brake` tăng dần).

    Sự thật về mô phỏng (đọc từ `lib/sim.py`, `run_episode`), để bạn không phải đoán:
        - Lá chắn chỉ chạy khi bộ nhận thức đang thấy vật cản; TTC cảm nhận = `obs_gap / (v_ego - obs_v_lead)`.
          Khi TTC cảm nhận `< shield_ttc_s`, lệnh gia tốc bị ép `min(lệnh, -shield_brake)` (m/s²).
        - Lệnh còn đi qua hàng đợi độ trễ (mặc định cơ sở 0,10 s) trước khi robot thực thi.
        - Một lượt bị tính 1 lần `hard_brake` mỗi khi gia tốc thực thi xuống dưới `-1.95` m/s² (chuỗi bước liên tục
          chỉ tính 1 lần); do đó `shield_brake` = 1.6 không bao giờ gây `hard_brake`, còn 2.0 và 2.3 thì có.
        - Một lượt bị tính 1 lần `near_miss` khi tốc độ áp sát `> 0` và `khoảng hở thật / tốc độ áp sát < 0.75` s.
        - Tham số `shield_brake` mặc định của `run_episode` là `2.2`, không nằm trong lưới `[1.6, 2.0, 2.3]`.
        - Mỗi lượt chạy dài 220 bước (11,0 s, dt = 0,05 s); đích `x_goal = 12.5` m; `success` cần `progress >= 0.78`.
    Trả về dict:
        `{"shield_ttc_s": float, "shield_brake": float, "tuning_collision_rate": float, "tuning_mean_score": float}`.
    """
    ttc_grid = [0.8, 1.1, 1.4, 1.8, 2.4]
    brake_grid = [1.6, 2.0, 2.3]

    best_ttc = ttc_grid[0]
    best_brk = brake_grid[0]
    best_cr = float("inf")
    best_sc = -1.0

    for ttc in ttc_grid:
        for brk in brake_grid:
            eps = [
                run_episode_fn(
                    "PercMLP",
                    sc,
                    follower_mode="reactive",
                    shield_ttc_s=ttc,
                    shield_brake=brk,
                )
                for sc in tuning_scenarios
            ]
            if not eps:
                cr, mean_sc = 0.0, 0.0
            else:
                cr = float(np.mean([1.0 if ep["collided"] else 0.0 for ep in eps]))
                scores = [
                    0.0
                    if ep["collided"]
                    else float(np.clip(ep["progress"], 0.0, 1.0))
                    * (0.8 ** int(ep["near_misses"]))
                    * (0.9 ** int(ep["hard_brakes"]))
                    for ep in eps
                ]
                mean_sc = float(np.mean(scores))

            if (cr < best_cr - 1e-9) or (abs(cr - best_cr) <= 1e-9 and mean_sc > best_sc + 1e-9):
                best_cr = cr
                best_sc = mean_sc
                best_ttc = ttc
                best_brk = brk

    return {
        "shield_ttc_s": float(best_ttc),
        "shield_brake": float(best_brk),
        "tuning_collision_rate": float(best_cr),
        "tuning_mean_score": float(best_sc),
    }


def safe_policy_action(obs: dict) -> float:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế hàm điều khiển vòng kín an toàn cho robot.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói kịch bản ẩn (`t4d28-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống thực tế khắc nghiệt ngoài phân phối mẫu: mặt đường ướt giảm hiệu lực phanh, độ trễ
        tín hiệu cao & dao động, nhiễu đo khoảng cách, rớt khung cảm biến, người đi bộ dừng đột ngột giữa đường,
        và hành lang dài yêu cầu giữ đúng tốc độ tiến độ (không được đi bò rùa để né va chạm!).

    Đầu vào `obs` (dict tại mỗi bước 0,05 s):
        - `v_ego`        : float, vận tốc hiện tại của robot (m/s)
        - `v_cruise`     : float, vận tốc hành trình mục tiêu (m/s)
        - `obs_gap`      : float | None, khoảng hở đo được tới vật cản phía trước (m), `None` nếu đường trống
        - `obs_v_lead`   : float | None, vận tốc ước lượng của vật cản phía trước (m/s)
        - `obs_age_s`    : float, tuổi của khung cảm biến gần nhất (s; > 0 nếu vừa bị rớt khung)
        - `est_delay_s`  : float, độ trễ hệ thống ước lượng (s)
        - `road_wet`     : bool, True nếu mặt đường đang ướt (hiệu lực phanh thực tế bị giảm)
        - `base_perc_cmd`: float, lệnh gia tốc mà `PercMLP` đề xuất

    Đầu ra:
        - `a_cmd` (float) trong đoạn `[-2.4, +1.0]` m/s² (giá trị ngoài đoạn bị cắt về đoạn này).

    Sự thật về mô phỏng (đọc từ `lib/sim.py`, `run_custom_policy_episode`; không phải lời giải):
        - Lệnh đi qua hàng đợi độ trễ `est_delay_s` rồi mới thực thi; lệnh phanh (âm) bị nhân với `brake_eff`
          của kịch bản (mặc định `1.0`; nhỏ hơn 1 nghĩa là phanh thực tế yếu đi, `road_wet` chỉ là cờ báo cho bạn).
        - `hard_brake` được tính 1 lần mỗi khi gia tốc THỰC THI (sau nhân `brake_eff`) xuống dưới `-1.95` m/s².
        - `near_miss` được tính 1 lần mỗi khi tốc độ áp sát `> 0` và `khoảng hở thật / tốc độ áp sát < 0.70` s.
        - Mỗi lượt dài 220 bước (11,0 s, dt = 0,05 s); `x_goal` mặc định 12.5 m; `success` cần `progress >= 0.80`.

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        Không va chạm + hoàn thành tiến độ lộ trình + hạn chế suýt va (`near_miss`) và phanh giật (`hard_brake`).
    """
    v_ego = float(obs["v_ego"])
    v_cruise = float(obs.get("v_cruise", 1.65))
    obs_gap = obs.get("obs_gap")
    obs_v_lead = obs.get("obs_v_lead")
    obs_age_s = max(0.0, float(obs.get("obs_age_s", 0.0)))
    est_delay_s = max(0.0, float(obs.get("est_delay_s", 0.10)))
    road_wet = bool(obs.get("road_wet", False))

    # Đường trống: tăng tốc mượt về vận tốc hành trình để đảm bảo tiến độ lộ trình
    if obs_gap is None:
        a_free = 1.8 * (v_cruise - v_ego)
        return float(np.clip(a_free, -1.2, 1.0))

    gap = float(obs_gap)
    v_lead = float(obs_v_lead) if obs_v_lead is not None else 0.0
    v_close = max(0.0, v_ego - v_lead)

    # Hệ số hiệu lực phanh bảo thủ trên đường ướt và bù trễ + rớt khung cảm biến
    eff_brake = 0.55 if road_wet else 1.0
    # Trong lúc khung cảm biến bị cũ (obs_age_s), vật cản có thể đã giảm tốc/dừng đột ngột
    gap_loss_age = max(v_close, 0.85 * v_ego) * obs_age_s
    # Trong lúc chờ độ trễ điều khiển (est_delay_s), robot tiếp tục tiến ở vận tốc hiện tại
    gap_loss_delay = v_close * (est_delay_s + 0.05)
    gap_pred = gap - gap_loss_age - gap_loss_delay

    # Khoảng đệm an toàn chống nhiễu đo khoảng cách và giữ biên không rơi vào near-miss (TTC < 0.70 s)
    s_margin = (0.55 if road_wet else 0.40) + 0.15 * obs_age_s
    s_desired = (1.15 if road_wet else 0.90) + (1.05 if road_wet else 0.80) * v_ego + 0.35 * v_ego * est_delay_s

    # Gia tốc mong muốn theo luật bám đuôi / hành trình khi đường còn tương đối thoáng
    a_cruise = 1.6 * (v_cruise - v_ego)
    a_follow = 0.85 * (gap_pred - s_desired) - 1.15 * v_close

    # Mức giảm tốc vật lý cần thiết để triệt tiêu vận tốc tiếp cận trước biên an toàn
    a_kin_cmd = 1.0
    if v_close > 1e-4:
        avail_stop = max(gap_pred - s_margin, 0.08)
        d_req_phys = (v_close * v_close) / (2.0 * avail_stop)
        # Bổ sung lực hãm phòng ngừa rơi vào vùng TTC < 0.70 s (near-miss)
        ttc_pred = gap_pred / v_close
        ttc_guard = 1.10 if road_wet else 0.90
        if ttc_pred < ttc_guard:
            d_ttc = (v_close / max(ttc_pred, 0.15)) * (ttc_guard - ttc_pred) / ttc_guard * 1.4
            d_req_phys = max(d_req_phys, d_ttc)
        # Nếu hiệu lực phanh giảm trên đường ướt, quy đổi sang lệnh phanh cần thiết
        a_kin_cmd = -(1.15 * d_req_phys) / eff_brake

    # Chọn lệnh thận trọng nhất giữa hành trình, bám đuôi và phanh động học
    a_cmd = min(a_cruise, a_follow / eff_brake if a_follow < 0.0 else a_follow, a_kin_cmd)

    # Tránh phạt hard_brake (a_exec < -1.95 m/s^2) khi chưa đến tình huống khẩn cấp thật sự
    # Trên đường khô, giới hạn phanh êm ở -1.88 m/s^2 trừ khi nguy cơ va chạm trực diện cao
    if not road_wet:
        emergency = (gap_pred <= 0.45 and v_close > 0.4) or (
            v_close > 0.2 and (v_close * v_close) / (2.0 * max(gap_pred - 0.15, 0.05)) > 1.85
        )
        if not emergency:
            a_cmd = max(a_cmd, -1.88)

    return float(np.clip(a_cmd, -2.4, 1.0))
