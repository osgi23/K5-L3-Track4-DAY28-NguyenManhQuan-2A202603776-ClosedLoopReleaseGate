"""ST2 (+5 điểm) · Săn kịch bản thất bại hiếm của PercMLP_plus bằng Cross-Entropy Method (CEM)
trên không gian (v_init, gap_cut, extra_delay_s) với ngân sách 120 lượt gọi lib.sim.run_episode,
đối chiếu hiệu suất với lấy mẫu Monte Carlo ngẫu nhiên đều.

Chạy:
    .venv/bin/python stretch/cem_hunter.py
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
from starter.scenarios import min_ttc  # noqa: E402


def eval_candidate(v_init: float, gap_cut: float, extra_delay_s: float) -> dict:
    """Chạy 1 lượt PercMLP_plus và tính mức độ nguy hiểm (thấp hơn = nguy hiểm hơn)."""
    sc = {
        "v_init": float(v_init),
        "t_cut": 2.0,
        "gap_cut": float(gap_cut),
        "v_lead": 0.05,
        "gap_rear": 2.7,
    }
    ep = sim.run_episode("PercMLP_plus", sc, follower_mode="reactive", extra_delay_s=float(extra_delay_s))
    ttc = min_ttc(ep["gaps_m"], ep["ego_speeds"], ep["lead_speeds"])
    ttc_finite = 0.0 if ep["collided"] else min(float(ttc), 10.0)
    is_failure = bool(ep["collided"]) or (ttc < 0.4)
    # Hàm mục tiêu để tối thiểu hoá: ưu tiên va chạm (-1.0), sau đó min_ttc nhỏ nhất
    objective = (-1.0 + 0.1 * float(ep["progress"])) if ep["collided"] else ttc_finite
    return {
        "v_init": round(float(v_init), 4),
        "gap_cut": round(float(gap_cut), 4),
        "extra_delay_s": round(float(extra_delay_s), 4),
        "collided": bool(ep["collided"]),
        "min_ttc_s": round(float(ttc_finite), 4),
        "is_failure": is_failure,
        "objective": float(objective),
    }


def run_cem_hunt(
    bounds: list[tuple[float, float]],
    budget: int = 120,
    n_iters: int = 6,
    elite_frac: float = 0.25,
    seed: int = 28,
) -> dict:
    """Săn lỗi bằng CEM (Gaussian diagonal cập nhật từ nhóm tinh hoa elite)."""
    rng = np.random.default_rng(seed)
    low = np.array([b[0] for b in bounds], dtype=float)
    high = np.array([b[1] for b in bounds], dtype=float)

    mean = 0.5 * (low + high)
    std = 0.35 * (high - low)
    min_std = 0.04 * (high - low)

    pop_per_iter = budget // n_iters
    all_records: list[dict] = []
    iter_summary: list[dict] = []

    for it in range(n_iters):
        n_pop = pop_per_iter if it < n_iters - 1 else (budget - len(all_records))
        if it == 0:
            # Vòng đầu thăm dò rộng đều trong miền
            samples = rng.uniform(low, high, size=(n_pop, len(bounds)))
        else:
            samples = rng.normal(mean, std, size=(n_pop, len(bounds)))
            samples = np.clip(samples, low, high)

        batch = [eval_candidate(x[0], x[1], x[2]) for x in samples]
        all_records.extend(batch)

        order = np.argsort([r["objective"] for r in batch])
        n_elite = max(3, int(round(elite_frac * n_pop)))
        elites = samples[order[:n_elite]]

        # Làm mượt cập nhật để tránh hội tụ sớm quá hẹp
        alpha = 0.75
        mean = alpha * np.mean(elites, axis=0) + (1.0 - alpha) * mean
        std = np.maximum(min_std, alpha * np.std(elites, axis=0) + (1.0 - alpha) * std)

        iter_summary.append({
            "iter": it + 1,
            "n_failures": sum(1 for r in batch if r["is_failure"]),
            "n_collisions": sum(1 for r in batch if r["collided"]),
            "best_ttc_s": round(min(r["min_ttc_s"] for r in batch), 4),
            "mean_params": [round(float(v), 3) for v in mean],
        })

    first_fail_call = next((i + 1 for i, r in enumerate(all_records) if r["is_failure"]), None)
    best = min(all_records, key=lambda r: r["objective"])
    return {
        "method": "CEM",
        "budget": len(all_records),
        "n_failures_ttc_lt_0_4_or_crash": sum(1 for r in all_records if r["is_failure"]),
        "n_collisions": sum(1 for r in all_records if r["collided"]),
        "first_failure_at_call": first_fail_call,
        "worst_case": best,
        "iter_summary": iter_summary,
    }


def run_monte_carlo(bounds: list[tuple[float, float]], budget: int = 120, seed: int = 28) -> dict:
    """Lấy mẫu Monte Carlo ngẫu nhiên đều cùng ngân sách để đối chiếu."""
    rng = np.random.default_rng(seed)
    low = np.array([b[0] for b in bounds], dtype=float)
    high = np.array([b[1] for b in bounds], dtype=float)
    samples = rng.uniform(low, high, size=(budget, len(bounds)))
    records = [eval_candidate(x[0], x[1], x[2]) for x in samples]
    first_fail_call = next((i + 1 for i, r in enumerate(records) if r["is_failure"]), None)
    best = min(records, key=lambda r: r["objective"])
    return {
        "method": "Uniform_Monte_Carlo",
        "budget": len(records),
        "n_failures_ttc_lt_0_4_or_crash": sum(1 for r in records if r["is_failure"]),
        "n_collisions": sum(1 for r in records if r["collided"]),
        "first_failure_at_call": first_fail_call,
        "worst_case": best,
    }


def main() -> None:
    # Miền 1: dải trễ nhỏ (0..0.25 s) và miền 2: mở rộng dải trễ lên 0..0.80 s trên miền biên an toàn (gap_cut 1.2..3.4 m)
    domains = {
        "standard_delay_0_to_0.25s": [(1.4, 2.2), (1.2, 3.4), (0.0, 0.25)],
        "extended_delay_0_to_0.80s": [(1.4, 2.2), (1.2, 3.4), (0.0, 0.80)],
    }
    out = {}
    for dname, bounds in domains.items():
        cem_res = run_cem_hunt(bounds, budget=120, n_iters=6, elite_frac=0.25, seed=28)
        mc_res = run_monte_carlo(bounds, budget=120, seed=28)
        mc_fails = mc_res["n_failures_ttc_lt_0_4_or_crash"]
        cem_fails = cem_res["n_failures_ttc_lt_0_4_or_crash"]
        out[dname] = {
            "bounds": {"v_init": bounds[0], "gap_cut": bounds[1], "extra_delay_s": bounds[2]},
            "cem": cem_res,
            "monte_carlo": mc_res,
            "failure_discovery_ratio_cem_vs_mc": round(cem_fails / mc_fails, 2) if mc_fails > 0 else float("inf"),
        }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
