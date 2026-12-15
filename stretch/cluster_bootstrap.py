"""ST1 (+5 điểm) · So sánh khoảng tin cậy Bootstrap theo cụm cảnh (Scene-Cluster Bootstrap)
với Episode/Frame Bootstrap độc lập và khoảng Wilson trên 60 kịch bản (15 cụm cảnh).

Chạy:
    .venv/bin/python stretch/cluster_bootstrap.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lib import sim  # noqa: E402
from lib.io import load_pack  # noqa: E402
from starter.diagnosis import scene_cluster_bootstrap_ci, wilson_interval  # noqa: E402


def episode_bootstrap_ci(
    ep_success: np.ndarray,
    n_boot: int = 2000,
    seed: int = 13,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Bootstrap độc lập theo từng lượt (giả định các lượt chạy độc lập nhau)."""
    ep = np.asarray(ep_success, dtype=float).ravel()
    n = len(ep)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    rates = np.mean(ep[idx], axis=1)
    lo, hi = np.percentile(rates, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)])
    return (float(lo), float(hi))


def intra_cluster_correlation(ep_success: np.ndarray, cluster_ids: np.ndarray) -> float:
    """Ước lượng hệ số tương quan nội cụm (ICC) đơn giản theo ANOVA một chiều."""
    y = np.asarray(ep_success, dtype=float).ravel()
    cids = np.asarray(cluster_ids).ravel()
    uniq = np.unique(cids)
    k = len(uniq)
    n = len(y)
    if k <= 1 or n <= k:
        return 0.0
    grand_mean = float(np.mean(y))
    ssb = 0.0
    ssw = 0.0
    sizes = []
    for u in uniq:
        grp = y[cids == u]
        m = len(grp)
        sizes.append(m)
        gmean = float(np.mean(grp))
        ssb += m * (gmean - grand_mean) ** 2
        ssw += float(np.sum((grp - gmean) ** 2))
    msb = ssb / (k - 1)
    msw = ssw / (n - k)
    m0 = float(np.mean(sizes))
    denom = msb + (m0 - 1.0) * msw
    if denom <= 1e-12:
        return 0.0
    return float((msb - msw) / denom)


def analyze_series(name: str, ep_success: np.ndarray, cluster_ids: np.ndarray, n_boot: int = 2000, seed: int = 13) -> dict:
    ep = np.asarray(ep_success, dtype=float).ravel()
    cids = np.asarray(cluster_ids).ravel()
    k_succ = int(np.sum(ep > 0.5))
    n = len(ep)
    w_lo, w_hi = wilson_interval(k_succ, n)
    ep_lo, ep_hi = episode_bootstrap_ci(ep, n_boot=n_boot, seed=seed)
    cl_lo, cl_hi = scene_cluster_bootstrap_ci(ep, cids, n_boot=n_boot, seed=seed)
    icc = intra_cluster_correlation(ep, cids)
    ep_w = ep_hi - ep_lo
    cl_w = cl_hi - cl_lo
    return {
        "name": name,
        "n_episodes": n,
        "n_clusters": int(len(np.unique(cids))),
        "success_rate": float(k_succ / n),
        "icc": round(icc, 4),
        "wilson_95": [round(w_lo, 4), round(w_hi, 4)],
        "wilson_width": round(w_hi - w_lo, 4),
        "episode_bootstrap_95": [round(ep_lo, 4), round(ep_hi, 4)],
        "episode_bootstrap_width": round(ep_w, 4),
        "scene_cluster_bootstrap_95": [round(cl_lo, 4), round(cl_hi, 4)],
        "scene_cluster_bootstrap_width": round(cl_w, 4),
        "width_ratio_cluster_vs_episode": round(cl_w / ep_w, 3) if ep_w > 1e-12 else 1.0,
    }


def main() -> None:
    pack = load_pack(LAB / "data" / "my_data")
    S = pack.scenarios
    sc_list = [
        {
            "v_init": float(S["v_init"][i]),
            "t_cut": float(S["t_cut"][i]),
            "gap_cut": float(S["gap_cut"][i]),
            "v_lead": float(S["v_lead"][i]),
            "gap_rear": float(S["gap_rear"][i]),
        }
        for i in range(len(S["v_init"]))
    ]
    cids = S["cluster_id"]

    v1_pass = np.array([
        sim.run_episode("SafeRule", sc_list[i], det_detect_delay_s=float(S["v1_delay"][i]), det_missed=bool(S["v1_missed"][i]))["success"]
        for i in range(len(sc_list))
    ], dtype=float)
    v2_mono_pass = np.array([
        sim.run_episode("PercMLP", sc_list[i], det_detect_delay_s=float(S["v2_delay"][i]), det_missed=bool(S["v2_missed"][i]))["success"]
        for i in range(len(sc_list))
    ], dtype=float)
    v2_patched_pass = np.array([
        sim.run_episode("PercMLP_plus", sc_list[i], det_detect_delay_s=float(S["v2_patched_delay"][i]), det_missed=bool(S["v2_patched_missed"][i]))["success"]
        for i in range(len(sc_list))
    ], dtype=float)

    # Thêm kịch bản đối chứng có tương quan cụm cảnh mạnh (15 cảnh x 4 cửa sổ liên tiếp: 12 cảnh đạt trọn, 3 cảnh trượt trọn)
    corr_cids = np.repeat(np.arange(15), 4)
    corr_pass = np.array([1.0] * 48 + [0.0] * 12, dtype=float)

    report = [
        analyze_series("v1 (SafeRule + det-v1)", v1_pass, cids),
        analyze_series("v2_monolith (PercMLP + det-v2)", v2_mono_pass, cids),
        analyze_series("v2_staged_patch (PercMLP_plus + det-v2_patched)", v2_patched_pass, cids),
        analyze_series("high_correlation_scenes (15 scenes x 4 frames, 80% pass)", corr_pass, corr_cids),
    ]
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
