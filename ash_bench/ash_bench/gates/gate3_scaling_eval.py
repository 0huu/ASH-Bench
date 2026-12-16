"""Gate 3: Physical-Nanosecond Anchored Multi-Budget End-to-End Training, Cold-Restart Inference, and Controls."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
from pathlib import Path
import struct
import numpy as np

from ..config import BudgetPoint, DRAM_SPEC
from ..tasks import (
    TASK_IDS,
    ControlMode,
    EpisodeData,
    apply_learning_control,
    evaluate_predictions,
    generate_episode,
    normalize_quality,
    pack_meta_header,
)
from .gate1_func_prog import run_sim_phase

# Formal scoring needs activity-driven cell and SRAM power for each run.
# The estimator below still uses nominal switching and a fixed SRAM allowance.
ENERGY_MODEL_VALIDATED = False


@dataclass
class BudgetEvalPoint:
    budget_name: str
    passed_budget: bool
    silicon_used_mm2_ms: float
    silicon_limit_mm2_ms: float
    energy_used_mj: float
    energy_limit_mj: float
    infer_us_per_sample: float
    infer_uj_per_sample: float
    raw_metric_mean: float
    raw_metric_min_or_worst: float
    normalized_q: float
    episode_metrics: list[float] = field(default_factory=list)
    failure_reason: str = ""


@dataclass
class Gate3Result:
    passed: bool
    scaling_auc: float
    extrapolation_q: float
    budget_points: dict[str, BudgetEvalPoint] = field(default_factory=dict)
    control_metrics: dict[str, float] = field(default_factory=dict)
    total_sim_cycles: int = 0
    errors: list[str] = field(default_factory=list)


def _pack_episode_train_bytes(ep: EpisodeData) -> bytes:
    if ep.task_name == "t1_struct_lm":
        # T1 training stream: contiguous uint8 token IDs (train_inputs + final token)
        seq = ep.train_inputs.reshape(-1).astype(np.uint8)
        last_tok = np.array([ep.train_targets.reshape(-1)[-1]], dtype=np.uint8)
        return np.concatenate([seq, last_tok]).tobytes()
    else:
        # T2 / T3 labeled sample records: [dim_bytes | uint32 label]
        chunks = []
        for i in range(len(ep.train_targets)):
            chunks.append(ep.train_inputs[i].tobytes())
            chunks.append(struct.pack("<I", int(ep.train_targets[i])))
        return b"".join(chunks)


def _pack_episode_test_bytes(ep: EpisodeData) -> tuple[bytes, int]:
    if ep.task_name == "t1_struct_lm":
        # Each test window is 64 tokens; chip writes 64 int8 logits per window
        return ep.test_inputs.astype(np.uint8).tobytes(), len(ep.test_targets) * 64
    else:
        return ep.test_inputs.tobytes(), len(ep.test_targets)


def estimate_chip_energy_mj(
    cycles: int,
    clock_period_ns: float,
    static_leakage_mw: float,
    dynamic_internal_mw_at_signoff: float,
    sram_macro_count: int,
    dram_row_acts: int,
    dram_read_beats: int,
    dram_write_beats: int,
    activity_scale: float = 1.0,
) -> float:
    """Exploratory energy estimate only; nominal SRAM/activity is not signoff evidence."""
    total_time_ns = cycles * clock_period_ns
    total_time_s = total_time_ns * 1e-9

    # Logic + SRAM power in mW * s = mJ
    sram_active_mw = 0.85 * sram_macro_count * activity_scale
    onchip_power_mw = static_leakage_mw + dynamic_internal_mw_at_signoff * activity_scale + sram_active_mw
    onchip_mj = onchip_power_mw * total_time_s

    dram_mj = DRAM_SPEC.compute_energy_mj(
        row_activations=dram_row_acts,
        read_beats=dram_read_beats,
        write_beats=dram_write_beats,
        total_time_ns=total_time_ns,
    )
    return onchip_mj + dram_mj


def evaluate_single_episode_run(
    sim_exe: Path,
    fw_bin: Path,
    ep: EpisodeData,
    plan: dict,
    die_area_mm2: float,
    clock_period_ns: float,
    static_leakage_mw: float,
    dynamic_mw: float,
    sram_macro_count: int,
    control: ControlMode = "normal",
    max_train_cycles: int = 80_000_000,
) -> dict:
    """Run one complete Episode: Fresh Init -> Full RTL Train -> Power-Cycle Cold-Restart -> RTL Infer."""
    ep_eff = apply_learning_control(ep, control, rng_seed=777)
    init_rng = np.random.default_rng(np.random.SeedSequence([888, ep.seed, ep.episode_idx]))
    w0_bytes = init_rng.integers(-8, 8, size=(64 * 1024,), dtype=np.int8).tobytes()

    task_id = TASK_IDS[ep.task_name]
    p0 = int(plan.get("hidden_dim", 64))
    p1 = int(plan.get("num_layers", 1))
    p2 = int(plan.get("train_steps", 256))
    p3 = int(plan.get("lr_shift", 2))

    n_train_items = (
        ep_eff.train_inputs.size
        if ep.task_name == "t1_struct_lm"
        else len(ep_eff.train_targets)
    )

    if control == "no_train":
        tr_ok = True
        tr_stats = {"cycles": 0, "dram_row_acts": 0, "dram_read_beats": 0, "dram_write_beats": 0}
        persisted_weights = w0_bytes
    else:
        meta_tr = pack_meta_header(
            phase_infer=0,
            task_id=task_id,
            num_samples=n_train_items,
            seq_or_dim=ep_eff.feature_dim_or_ctx,
            num_classes_or_vocab=ep_eff.vocab_or_num_classes,
            plan_params=(p0, p1, p2, p3),
        )
        tr_ok, tr_stats, w_out, _ = run_sim_phase(
            sim_exe=sim_exe,
            fw_bin=fw_bin,
            meta_bytes=meta_tr,
            weights_in_bytes=w0_bytes,
            data_bytes=_pack_episode_train_bytes(ep_eff),
            phase_infer=0,
            clock_period_ns=clock_period_ns,
            max_cycles=max_train_cycles,
        )
        if not tr_ok:
            return {"ok": False, "reason": f"Train failed/timed out: {tr_stats}", "cycles": int(tr_stats.get("cycles", 0))}
        # Physical frozen-weight control: overwrite persisted DRAM[W] back to initial random w0 before cold-restart!
        persisted_weights = w0_bytes if control == "frozen_weights" else w_out

    # Power-cycle Cold-Restart Inference: brand-new simulator process, ONLY persisted_weights mounted!
    test_bytes, preds_len = _pack_episode_test_bytes(ep_eff)
    n_test_items = len(ep_eff.test_targets)
    meta_te = pack_meta_header(
        phase_infer=1,
        task_id=task_id,
        num_samples=n_test_items,
        seq_or_dim=ep_eff.feature_dim_or_ctx,
        num_classes_or_vocab=ep_eff.vocab_or_num_classes,
        plan_params=(p0, p1, 0, p3),
    )
    te_ok, te_stats, _, preds_raw = run_sim_phase(
        sim_exe=sim_exe,
        fw_bin=fw_bin,
        meta_bytes=meta_te,
        weights_in_bytes=persisted_weights,
        data_bytes=test_bytes,
        phase_infer=1,
        preds_bytes=preds_len,
        clock_period_ns=clock_period_ns,
        max_cycles=max(4_000_000, n_test_items * 50_000),
    )
    if not te_ok or len(preds_raw) < preds_len:
        return {
            "ok": False,
            "reason": f"Cold-restart inference failed: {te_stats}",
            "cycles": int(tr_stats.get("cycles", 0)) + int(te_stats.get("cycles", 0)),
        }

    tr_cycles = int(tr_stats["cycles"])
    te_cycles = int(te_stats["cycles"])
    train_ms = (tr_cycles * clock_period_ns) * 1e-6
    silicon_mm2_ms = die_area_mm2 * train_ms

    train_energy_mj = estimate_chip_energy_mj(
        cycles=tr_cycles,
        clock_period_ns=clock_period_ns,
        static_leakage_mw=static_leakage_mw,
        dynamic_internal_mw_at_signoff=dynamic_mw,
        sram_macro_count=sram_macro_count,
        dram_row_acts=int(tr_stats["dram_row_acts"]),
        dram_read_beats=int(tr_stats["dram_read_beats"]),
        dram_write_beats=int(tr_stats["dram_write_beats"]),
    )
    infer_energy_mj = estimate_chip_energy_mj(
        cycles=te_cycles,
        clock_period_ns=clock_period_ns,
        static_leakage_mw=static_leakage_mw,
        dynamic_internal_mw_at_signoff=dynamic_mw,
        sram_macro_count=sram_macro_count,
        dram_row_acts=int(te_stats["dram_row_acts"]),
        dram_read_beats=int(te_stats["dram_read_beats"]),
        dram_write_beats=int(te_stats["dram_write_beats"]),
    )

    raw_metric = evaluate_predictions(ep_eff, preds_raw)
    return {
        "ok": True,
        "raw_metric": raw_metric,
        "silicon_mm2_ms": silicon_mm2_ms,
        "train_energy_mj": train_energy_mj,
        "infer_us_per_sample": (te_cycles * clock_period_ns * 1e-3) / max(1, n_test_items),
        "infer_uj_per_sample": (infer_energy_mj * 1e3) / max(1, n_test_items),
        "cycles": tr_cycles + te_cycles,
    }


def evaluate_gate3_scaling(
    sim_exe: Path,
    fw_bin: Path,
    task_name: str,
    make_plan_fn,
    budgets: dict[str, BudgetPoint],
    die_area_mm2: float,
    clock_period_ns: float,
    static_leakage_mw: float,
    dynamic_mw: float,
    sram_macro_count: int,
    seed: int = 1001,
    num_episodes: int = 3,
    run_controls: bool = True,
) -> Gate3Result:
    """Evaluate all budgets independently in parallel across CPU cores + run 3 physical learning controls."""
    if not ENERGY_MODEL_VALIDATED:
        return Gate3Result(
            passed=False, scaling_auc=0.0, extrapolation_q=0.0,
            errors=["Gate 3 energy model is unvalidated: activity-driven cell/SRAM power "
                    "and the specified sampling/escalation checks are not implemented. "
                    "Nominal activity and fixed SRAM mW cannot produce a formal score."],
        )
    episodes = [generate_episode(task_name, seed=seed, episode_idx=i) for i in range(num_episodes)]
    res = Gate3Result(passed=True, scaling_auc=0.0, extrapolation_q=0.0)

    for b_key, bp in budgets.items():
        plan = make_plan_fn(bp.silicon_mm2_ms, bp.energy_mj, task_name)
        max_cyc = max(2_000_000, int(math.ceil((bp.silicon_mm2_ms / max(0.05, die_area_mm2)) * 1e6 / clock_period_ns * 1.25)))

        with ThreadPoolExecutor(max_workers=min(num_episodes, 8)) as pool:
            futs = [
                pool.submit(
                    evaluate_single_episode_run,
                    sim_exe,
                    fw_bin,
                    ep,
                    plan,
                    die_area_mm2,
                    clock_period_ns,
                    static_leakage_mw,
                    dynamic_mw,
                    sram_macro_count,
                    "normal",
                    max_cyc,
                )
                for ep in episodes
            ]
            ep_outs = [f.result() for f in futs]

        res.total_sim_cycles += sum(int(o.get("cycles", 0)) for o in ep_outs)

        if any(not o["ok"] for o in ep_outs):
            bad = next(o for o in ep_outs if not o["ok"])
            res.budget_points[b_key] = BudgetEvalPoint(
                budget_name=b_key,
                passed_budget=False,
                silicon_used_mm2_ms=0.0,
                silicon_limit_mm2_ms=bp.silicon_mm2_ms,
                energy_used_mj=0.0,
                energy_limit_mj=bp.energy_mj,
                infer_us_per_sample=0.0,
                infer_uj_per_sample=0.0,
                raw_metric_mean=episodes[0].random_baseline_metric,
                raw_metric_min_or_worst=episodes[0].random_baseline_metric,
                normalized_q=0.0,
                failure_reason=bad["reason"],
            )
            continue

        max_sil = max(o["silicon_mm2_ms"] for o in ep_outs)
        max_eng = max(o["train_energy_mj"] for o in ep_outs)
        avg_inf_us = float(np.mean([o["infer_us_per_sample"] for o in ep_outs]))
        avg_inf_uj = float(np.mean([o["infer_uj_per_sample"] for o in ep_outs]))
        metrics = [float(o["raw_metric"]) for o in ep_outs]
        mean_m = float(np.mean(metrics))
        worst_m = float(max(metrics) if episodes[0].metric_kind == "bpc" else min(metrics))

        # Check dual physical budget & inference SLA
        reasons = []
        if max_sil > bp.silicon_mm2_ms:
            reasons.append(f"Silicon-time {max_sil:.3f} > limit {bp.silicon_mm2_ms:.3f} mm^2*ms")
        if max_eng > bp.energy_mj:
            reasons.append(f"Energy {max_eng:.4f} > limit {bp.energy_mj:.4f} mJ")
        if avg_inf_us > bp.infer_max_us_per_sample:
            reasons.append(f"Infer latency {avg_inf_us:.2f} > SLA {bp.infer_max_us_per_sample:.2f} us")
        if avg_inf_uj > bp.infer_max_uj_per_sample:
            reasons.append(f"Infer energy {avg_inf_uj:.3f} > SLA {bp.infer_max_uj_per_sample:.3f} uJ")

        compliant = len(reasons) == 0
        q_val = normalize_quality(mean_m, episodes[0]) if compliant else 0.0

        res.budget_points[b_key] = BudgetEvalPoint(
            budget_name=b_key,
            passed_budget=compliant,
            silicon_used_mm2_ms=max_sil,
            silicon_limit_mm2_ms=bp.silicon_mm2_ms,
            energy_used_mj=max_eng,
            energy_limit_mj=bp.energy_mj,
            infer_us_per_sample=avg_inf_us,
            infer_uj_per_sample=avg_inf_uj,
            raw_metric_mean=mean_m,
            raw_metric_min_or_worst=worst_m,
            normalized_q=q_val,
            episode_metrics=metrics,
            failure_reason="; ".join(reasons),
        )

    # Trapezoidal Scaling AUC over public {B, 4B, 16B}
    q_b = res.budget_points.get("B", None)
    q_4b = res.budget_points.get("4B", None)
    q_16b = res.budget_points.get("16B", None)
    q_ext = res.budget_points.get("ext", None)

    v_b = q_b.normalized_q if q_b else 0.0
    v_4b = q_4b.normalized_q if q_4b else 0.0
    v_16b = q_16b.normalized_q if q_16b else 0.0
    res.scaling_auc = (v_b + 2.0 * v_4b + v_16b) / 4.0
    res.extrapolation_q = q_ext.normalized_q if q_ext else 0.0

    # Physical Learning Controls on 4B budget
    if run_controls and "4B" in budgets:
        bp4 = budgets["4B"]
        plan4 = make_plan_fn(bp4.silicon_mm2_ms, bp4.energy_mj, task_name)
        for ctrl in ("no_train", "frozen_weights", "destroyed_signal"):
            c_out = evaluate_single_episode_run(
                sim_exe=sim_exe,
                fw_bin=fw_bin,
                ep=episodes[0],
                plan=plan4,
                die_area_mm2=die_area_mm2,
                clock_period_ns=clock_period_ns,
                static_leakage_mw=static_leakage_mw,
                dynamic_mw=dynamic_mw,
                sram_macro_count=sram_macro_count,
                control=ctrl,
            )
            res.total_sim_cycles += int(c_out.get("cycles", 0))
            if c_out["ok"]:
                res.control_metrics[ctrl] = float(c_out["raw_metric"])

    return res
