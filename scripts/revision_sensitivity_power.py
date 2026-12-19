# -*- coding: utf-8 -*-
"""Reproducible sensitivity, leading-space mechanism, and TOST power/MDE analysis
for the INJOIT major revision (Kachalov & Fersman).

Computes strictly from frozen repository data (`expansion_wipo_v1/`) and saves
machine-readable results to `expansion_wipo_v1/results/sensitivity/revision_sensitivity_power.json`:
  1. Leading-space mechanism (`isolated_0` vs `isolated_sp`, N=131, K=110).
  2. Post-audit v1.2 sensitivity:
     - re-including excluded pair `EXP_SPOOL: spool valve / золотник`
       (matched under exact protocol rules to `S1_285: sailing ship / парусник`),
     - reverting plural normalizations (`EXP04: витки -> витоки`,
       `EXP37: электромагнитные тормоза -> электромагнитные тормозы`).
  3. Additional revision checks:
     - monolingual geometric ratios `T(RU_tech)/T(RU_ctrl)` and `T(EN_tech)/T(EN_ctrl)`,
     - matched (N=131) vs unmatched (N=28) technical G and mean character lengths,
     - unadjusted R_raw(N=112) vs R_adj_freq(N=112) on the frequency-complete subsample,
     - Table I lexical-family reconciliation (Phase 1 graph vs unified v1.2 graph).
  4. Cluster-bootstrap SEs, Monte Carlo TOST power (S=2000), and (when scipy is
     available via `--power-only` or directly) exact analytical t(df=K-1) TOST
     power, minimum 80%-power equivalence margin, two-sided difference-test MDE,
     required joint clusters K_80, and one-sided upper non-inferiority power.

Usage (from project root):
    .venv\\Scripts\\python.exe scripts\\revision_sensitivity_power.py
    python scripts\\revision_sensitivity_power.py --power-only   # adds exact scipy t/nct analytics
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "expansion_wipo_v1"
OUT_JSON = EXP / "results" / "sensitivity" / "revision_sensitivity_power.json"

SEED = 20260918
MC_SEED = 20261219
BOOTSTRAP_REPS = 5000
MC_REPS = 2000
DELTA = 0.095
TOKENIZERS = ["o200k_base", "cl100k_base", "qwen2.5-7b-instruct"]


def add_joint_clusters(pf: pd.DataFrame) -> pd.DataFrame:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _, r in pf.iterrows():
        union("T:" + str(r["family_id"]), "C:" + str(r["control_family_id"]))
    pf = pf.copy()
    pf["cluster_id"] = ["cl_" + find("T:" + str(f)) for f in pf["family_id"]]
    return pf


def extract_ctrl_keys(ru: str, en: str) -> set[str]:
    keys: set[str] = set()
    rw, ew = str(ru).lower().split(), str(en).lower().split()
    if rw:
        h = (
            rw[-1]
            if (rw[0].endswith(("ый", "ий", "ой", "ая", "яя", "ое", "ее", "ые", "ие")) and len(rw) > 1)
            else rw[0]
        )
        keys.add(f"ru:{h}")
    if ew:
        keys.add(f"en:{ew[-1]}")
    return keys


def boot_R(pf: pd.DataFrame, suffix: str = "", reps: int = BOOTSTRAP_REPS, seed: int = SEED) -> dict:
    d_arr = (
        np.log(pf[f"T_ru_tech{suffix}"] / pf[f"T_en_tech{suffix}"])
        - np.log(pf[f"T_ru_ctrl{suffix}"] / pf[f"T_en_ctrl{suffix}"])
    ).to_numpy(float)
    fams = pf["cluster_id"].unique()
    idx_by_fam = [np.flatnonzero((pf["cluster_id"] == f).to_numpy()) for f in fams]
    rng = np.random.default_rng(seed)
    draws = np.empty(reps)
    for b in range(reps):
        pick = rng.integers(0, len(fams), size=len(fams))
        idx = np.concatenate([idx_by_fam[p] for p in pick])
        draws[b] = d_arr[idx].mean()
    lo95, hi95 = np.percentile(draws, [2.5, 97.5])
    lo90, hi90 = np.percentile(draws, [5.0, 95.0])
    d_bar = float(d_arr.mean())
    K = len(fams)
    N = len(d_arr)
    cl_sums = np.array([(d_arr[ix] - d_bar).sum() for ix in idx_by_fam])
    se_cl = float(np.sqrt((K / (K - 1)) * np.sum(cl_sums ** 2) / (N ** 2)))
    g_tech = float(np.exp(np.log(pf[f"T_ru_tech{suffix}"] / pf[f"T_en_tech{suffix}"]).mean()))
    g_ctrl = float(np.exp(np.log(pf[f"T_ru_ctrl{suffix}"] / pf[f"T_en_ctrl{suffix}"]).mean()))
    return {
        "N": int(N),
        "K": int(K),
        "R": float(np.exp(d_bar)),
        "lnR": d_bar,
        "G_tech": g_tech,
        "G_ctrl": g_ctrl,
        "mean_T_ru_tech": float(pf[f"T_ru_tech{suffix}"].mean()),
        "mean_T_en_tech": float(pf[f"T_en_tech{suffix}"].mean()),
        "mean_T_ru_ctrl": float(pf[f"T_ru_ctrl{suffix}"].mean()),
        "mean_T_en_ctrl": float(pf[f"T_en_ctrl{suffix}"].mean()),
        "ci90": [float(np.exp(lo90)), float(np.exp(hi90))],
        "ci95": [float(np.exp(lo95)), float(np.exp(hi95))],
        "w95_ln": float(hi95 - lo95),
        "se_boot": float(draws.std(ddof=1)),
        "se_cl": se_cl,
        "ci90_inside": bool(np.exp(lo90) >= math.exp(-DELTA) and np.exp(hi90) <= math.exp(DELTA)),
        "ci95_inside": bool(np.exp(lo95) >= math.exp(-DELTA) and np.exp(hi95) <= math.exp(DELTA)),
    }


def boot_M(df_tok: pd.DataFrame, reps: int = BOOTSTRAP_REPS, seed: int = SEED) -> dict:
    m_arr = (
        (df_tok["T_ru_pl_iso0"] - df_tok["T_ru_sg_iso0"])
        - (df_tok["T_en_pl_iso0"] - df_tok["T_en_sg_iso0"])
    ).to_numpy(float)
    fams = df_tok["family_id"].unique()
    idx_by_fam = [np.flatnonzero((df_tok["family_id"] == f).to_numpy()) for f in fams]
    rng = np.random.default_rng(seed)
    draws = np.empty(reps)
    for b in range(reps):
        pick = rng.integers(0, len(fams), size=len(fams))
        idx = np.concatenate([idx_by_fam[p] for p in pick])
        draws[b] = m_arr[idx].mean()
    lo95, hi95 = np.percentile(draws, [2.5, 97.5])
    return {
        "N": int(len(df_tok)),
        "K": int(len(fams)),
        "M": float(m_arr.mean()),
        "ci95": [float(lo95), float(hi95)],
    }


def find_best_free_control(
    match_df: pd.DataFrame,
    w_ru: int,
    w_en: int,
    cru_t: int,
    cen_t: int,
    extra_used_ids: set[str] | None = None,
    extra_used_en: set[str] | None = None,
    extra_used_ru: set[str] | None = None,
) -> dict | None:
    used_ids = set(match_df["ctrl_cand_id"].astype(str)) | (extra_used_ids or set())
    used_en = set(match_df["ctrl_EN"].astype(str).str.strip().str.lower()) | (extra_used_en or set())
    used_ru = set(match_df["ctrl_RU"].astype(str).str.strip().str.lower()) | (extra_used_ru or set())

    manual_excl_pairs, manual_excl_terms = set(), set()
    with open(EXP / "raw" / "control" / "manual_exclusions.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            en = str(r.get("term_en", "")).strip().lower()
            ru = str(r.get("term_ru", "")).strip().lower()
            if en and ru:
                manual_excl_pairs.add((en, ru))
            if en:
                manual_excl_terms.add(en)
            if ru:
                manual_excl_terms.add(ru)

    cands = []
    for s_file, s_name in [
        (EXP / "raw" / "control" / "control_candidates_s1.csv", "Concepticon"),
        (EXP / "raw" / "control" / "control_candidates_s2.csv", "Wiktionary"),
    ]:
        with open(s_file, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cid = str(r.get("cand_id", "")).strip()
                if cid in used_ids:
                    continue
                ru = str(r.get("RU", "")).strip().lower()
                en = str(r.get("EN", "")).strip().lower()
                if not ru or not en:
                    continue
                if (en, ru) in manual_excl_pairs or en in manual_excl_terms or ru in manual_excl_terms:
                    continue
                if en in used_en or ru in used_ru:
                    continue
                if r.get("reject_reason", "") and str(r.get("reject_reason", "")).strip():
                    continue
                if len(ru.split()) == w_ru and len(en.split()) == w_en:
                    cru, cen = len(ru.replace(" ", "")), len(en.replace(" ", ""))
                    if abs(cru_t - cru) <= 4 and abs(cen_t - cen) <= 4:
                        cands.append(
                            {
                                "score": abs(cru_t - cru) + abs(cen_t - cen),
                                "cand_id": cid,
                                "ctrl_RU": ru,
                                "ctrl_EN": en,
                                "d_RU": abs(cru_t - cru),
                                "d_EN": abs(cen_t - cen),
                                "source": s_name,
                            }
                        )
    cands.sort(key=lambda x: (x["score"], x["cand_id"]))
    return cands[0] if cands else None


def run_data_stage() -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from tok_pilot import backends, metrics

    bks = backends.load_all()
    tech_wide = pd.read_csv(EXP / "results" / "combined" / "analysis_wide.csv")
    ctrl_wide = pd.read_csv(EXP / "results" / "control" / "analysis_wide.csv")
    match_df = pd.read_csv(EXP / "data" / "matching_pairs_combined.csv")
    concepts_comb = pd.read_csv(EXP / "data" / "concepts_combined.csv")

    def count_tok(tid: str, s: str) -> int:
        return len(bks[tid].encode(s).ids)

    ctrl_spool = find_best_free_control(match_df, 1, 2, len("золотник"), len("spoolvalve"))
    s_comb = json.loads((EXP / "results" / "combined" / "summary.json").read_text(encoding="utf-8"))
    base_match_df = pd.read_csv(ROOT / "data" / "control" / "matching_pairs.csv")
    base_concepts = pd.read_csv(ROOT / "data" / "real" / "concepts_pilot.csv")

    base_ids = set(base_match_df["tech_concept_id"].astype(str))
    new_ids = set(match_df[match_df["tech_cohort"] == "wipo_expansion_v1"]["tech_concept_id"].astype(str))
    matched_set = base_ids | new_ids

    valve_fams = concepts_comb[
        concepts_comb["term_en_sg"].str.contains("valve", case=False, na=False)
        | concepts_comb["term_ru_sg"].str.contains("клапан|золотник", case=False, na=False)
    ]
    t_fam_valve = valve_fams[valve_fams["term_en_sg"].str.endswith("valve")]["family_id"].iloc[0]

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "mc_seed": MC_SEED,
        "bootstrap_reps": BOOTSTRAP_REPS,
        "mc_reps": MC_REPS,
        "equivalence_margin_ln_r": DELTA,
        "equivalence_bounds_r": [math.exp(-DELTA), math.exp(DELTA)],
        "matched_excluded_items": {
            "spool_valve": ctrl_spool,
            "spool_valve_tech_family": t_fam_valve,
        },
        "table1_family_reconciliation": {
            "baseline_76_old_pilot_graph": int(base_concepts[base_concepts["concept_id"].astype(str).isin(base_ids)]["family_id"].nunique()),
            "baseline_76_unified_v12_graph": int(concepts_comb[concepts_comb["concept_id"].astype(str).isin(base_ids)]["family_id"].nunique()),
            "new_55_unified_v12_graph": int(concepts_comb[concepts_comb["concept_id"].astype(str).isin(new_ids)]["family_id"].nunique()),
            "combined_131_unified_v12_graph": int(concepts_comb[concepts_comb["concept_id"].astype(str).isin(matched_set)]["family_id"].nunique()),
            "all_159_technical_families": int(concepts_comb["family_id"].nunique()),
        },
        "leading_space_mechanism": {},
        "monolingual_ratios": {},
        "unmatched_28_comparison": {},
        "frequency_subsample_112": {},
        "pre_audit_sensitivity": {},
        "cluster_se_inputs": {},
    }

    for tid in TOKENIZERS:
        t_sub = tech_wide[tech_wide["tokenizer_id"] == tid].set_index("concept_id")
        c_sub = ctrl_wide[ctrl_wide["tokenizer_id"] == tid].set_index("concept_id")
        rows = []
        for _, m in match_df.iterrows():
            t_id = str(m["tech_concept_id"])
            c_id = f"CTRL_{m['ctrl_cand_id']}"
            tt, cc = t_sub.loc[t_id], c_sub.loc[c_id]
            rows.append(
                {
                    "concept_id": t_id,
                    "family_id": tt["family_id"],
                    "control_family_id": cc["family_id"],
                    "T_ru_tech": tt["T_ru_sg_iso0"],
                    "T_en_tech": tt["T_en_sg_iso0"],
                    "T_ru_ctrl": cc["T_ru_sg_iso0"],
                    "T_en_ctrl": cc["T_en_sg_iso0"],
                    "T_ru_tech_sp": tt["T_ru_sg_isosp"],
                    "T_en_tech_sp": tt["T_en_sg_isosp"],
                    "T_ru_ctrl_sp": cc["T_ru_sg_isosp"],
                    "T_en_ctrl_sp": cc["T_en_sg_isosp"],
                }
            )
        pf_base = add_joint_clusters(pd.DataFrame(rows))
        r0 = boot_R(pf_base, "")
        rsp = boot_R(pf_base, "_sp")

        en_ctrl_pct = (rsp["mean_T_en_ctrl"] / r0["mean_T_en_ctrl"] - 1.0) * 100.0
        en_tech_pct = (rsp["mean_T_en_tech"] / r0["mean_T_en_tech"] - 1.0) * 100.0
        ru_ctrl_pct = (rsp["mean_T_ru_ctrl"] / r0["mean_T_ru_ctrl"] - 1.0) * 100.0
        ru_tech_pct = (rsp["mean_T_ru_tech"] / r0["mean_T_ru_tech"] - 1.0) * 100.0

        out["leading_space_mechanism"][tid] = {
            "isolated_0": r0,
            "isolated_sp": rsp,
            "mean_change_pct": {
                "EN_ctrl": en_ctrl_pct,
                "EN_tech": en_tech_pct,
                "RU_ctrl": ru_ctrl_pct,
                "RU_tech": ru_tech_pct,
            },
        }

        # Monolingual geometric ratios T(RU_tech)/T(RU_ctrl) & T(EN_tech)/T(EN_ctrl)
        out["monolingual_ratios"][tid] = {}
        for mode_name, suf in [("isolated_0", ""), ("isolated_sp", "_sp")]:
            ru_geo = float(np.exp(np.log(pf_base[f"T_ru_tech{suf}"] / pf_base[f"T_ru_ctrl{suf}"]).mean()))
            en_geo = float(np.exp(np.log(pf_base[f"T_en_tech{suf}"] / pf_base[f"T_en_ctrl{suf}"]).mean()))
            out["monolingual_ratios"][tid][mode_name] = {
                "RU_tech_over_ctrl_geo": ru_geo,
                "EN_tech_over_ctrl_geo": en_geo,
                "R_check": ru_geo / en_geo,
            }

        # Unmatched (N=28) vs matched (N=131) technical G and mean character lengths
        tw_tid = tech_wide[tech_wide["tokenizer_id"] == tid]
        m_sub = tw_tid[tw_tid["concept_id"].astype(str).isin(matched_set)]
        u_sub = tw_tid[~tw_tid["concept_id"].astype(str).isin(matched_set)]
        out["unmatched_28_comparison"][tid] = {
            "N_matched": int(len(m_sub)),
            "N_unmatched": int(len(u_sub)),
            "G_all_iso0": float(np.exp(np.log(tw_tid["T_ru_sg_iso0"] / tw_tid["T_en_sg_iso0"]).mean())),
            "G_matched_iso0": float(np.exp(np.log(m_sub["T_ru_sg_iso0"] / m_sub["T_en_sg_iso0"]).mean())),
            "G_unmatched_iso0": float(np.exp(np.log(u_sub["T_ru_sg_iso0"] / u_sub["T_en_sg_iso0"]).mean())),
            "G_matched_isosp": float(np.exp(np.log(m_sub["T_ru_sg_isosp"] / m_sub["T_en_sg_isosp"]).mean())),
            "G_unmatched_isosp": float(np.exp(np.log(u_sub["T_ru_sg_isosp"] / u_sub["T_en_sg_isosp"]).mean())),
            "mean_chars_RU_matched": float(m_sub["C_ru_sg"].mean()),
            "mean_chars_EN_matched": float(m_sub["C_en_sg"].mean()),
            "mean_chars_RU_unmatched": float(u_sub["C_ru_sg"].mean()),
            "mean_chars_EN_unmatched": float(u_sub["C_en_sg"].mean()),
        }

        # Unadjusted R_raw on the exact N=112 frequency-complete pairs
        ds_112 = []
        for _, mr in match_df.iterrows():
            tt = t_sub.loc[mr["tech_concept_id"]]
            cc = c_sub.loc[f"CTRL_{mr['ctrl_cand_id']}"]
            fmiss = tt["Fmiss_ru_sg"] + tt["Fmiss_en_sg"] + cc["Fmiss_ru_sg"] + cc["Fmiss_en_sg"]
            if fmiss == 0 and np.isfinite([tt["F_ru_sg"], tt["F_en_sg"], cc["F_ru_sg"], cc["F_en_sg"]]).all():
                ds_112.append(
                    np.log(tt["T_ru_sg_iso0"] / tt["T_en_sg_iso0"])
                    - np.log(cc["T_ru_sg_iso0"] / cc["T_en_sg_iso0"])
                )
        out["frequency_subsample_112"][tid] = {
            "N": len(ds_112),
            "R_raw_N112": float(np.exp(np.mean(ds_112))),
            "R_adj_freq_N112": float(
                s_comb["by_tokenizer"][tid]["matched_control"]["R_adjusted_frequency"]["R_adjusted"]
            ),
        }

        # Store centered diffs & cluster indices for exact Monte Carlo / scipy power check
        out["cluster_se_inputs"][tid] = {}
        for mode_name, suf, r_info in [("isolated_0", "", r0), ("isolated_sp", "_sp", rsp)]:
            d_arr = (
                np.log(pf_base[f"T_ru_tech{suf}"] / pf_base[f"T_en_tech{suf}"])
                - np.log(pf_base[f"T_ru_ctrl{suf}"] / pf_base[f"T_en_ctrl{suf}"])
            ).to_numpy(float)
            d_c = d_arr - d_arr.mean()
            fams = pf_base["cluster_id"].unique()
            cl_idx = [np.flatnonzero((pf_base["cluster_id"] == f).to_numpy()) for f in fams]
            out["cluster_se_inputs"][tid][mode_name] = {
                "N": r_info["N"],
                "K": r_info["K"],
                "lnR": r_info["lnR"],
                "R": r_info["R"],
                "se_boot": r_info["se_boot"],
                "se_cl": r_info["se_cl"],
                "d_centered": d_c.tolist(),
                "cluster_idx": [ix.tolist() for ix in cl_idx],
            }

        # Pre-audit sensitivity: +spool valve / золотник (valve family & own family)
        c_keys = extract_ctrl_keys(ctrl_spool["ctrl_RU"], ctrl_spool["ctrl_EN"])
        c_fam_id = f"CFAM_{ctrl_spool['cand_id']}"
        for _, mr in match_df.iterrows():
            if extract_ctrl_keys(mr["ctrl_RU"], mr["ctrl_EN"]) & c_keys:
                c_fam_id = c_sub.loc[f"CTRL_{mr['ctrl_cand_id']}"]["family_id"]
                break

        row_spool = {
            "concept_id": "EXP_SPOOL",
            "family_id": t_fam_valve,
            "control_family_id": c_fam_id,
            "T_ru_tech": count_tok(tid, "золотник"),
            "T_en_tech": count_tok(tid, "spool valve"),
            "T_ru_ctrl": count_tok(tid, ctrl_spool["ctrl_RU"]),
            "T_en_ctrl": count_tok(tid, ctrl_spool["ctrl_EN"]),
            "T_ru_tech_sp": count_tok(tid, " золотник"),
            "T_en_tech_sp": count_tok(tid, " spool valve"),
            "T_ru_ctrl_sp": count_tok(tid, " " + ctrl_spool["ctrl_RU"]),
            "T_en_ctrl_sp": count_tok(tid, " " + ctrl_spool["ctrl_EN"]),
        }
        pf_sp_vf = add_joint_clusters(
            pd.concat([pf_base.drop(columns=["cluster_id"]), pd.DataFrame([row_spool])], ignore_index=True)
        )
        row_spool_own = dict(row_spool, family_id="FAM_SPOOL_OWN")
        pf_sp_own = add_joint_clusters(
            pd.concat([pf_base.drop(columns=["cluster_id"]), pd.DataFrame([row_spool_own])], ignore_index=True)
        )

        # G and M sensitivity (including reverting EXP04/EXP37 plural normalizations)
        tw_sub = tech_wide[tech_wide["tokenizer_id"] == tid].copy()
        m_v12 = boot_M(tw_sub)
        tw_unnorm = tw_sub.copy()
        tw_unnorm.loc[tw_unnorm["concept_id"] == "EXP04", "T_ru_pl_iso0"] = count_tok(tid, "витоки")
        tw_unnorm.loc[tw_unnorm["concept_id"] == "EXP37", "T_ru_pl_iso0"] = count_tok(
            tid, "электромагнитные тормозы"
        )
        m_unnorm = boot_M(tw_unnorm)
        tw_unnorm_spool = pd.concat(
            [
                tw_unnorm,
                pd.DataFrame(
                    [
                        {
                            "concept_id": "EXP_SPOOL",
                            "family_id": t_fam_valve,
                            "stratum": "C",
                            "T_ru_sg_iso0": count_tok(tid, "золотник"),
                            "T_en_sg_iso0": count_tok(tid, "spool valve"),
                            "T_ru_pl_iso0": count_tok(tid, "золотники"),
                            "T_en_pl_iso0": count_tok(tid, "spool valves"),
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        m_unnorm_spool = boot_M(tw_unnorm_spool)
        g_v12 = metrics.cluster_bootstrap(tw_sub, metrics.stat_G, reps=BOOTSTRAP_REPS, seed=SEED)
        g_plus = metrics.cluster_bootstrap(tw_unnorm_spool, metrics.stat_G, reps=BOOTSTRAP_REPS, seed=SEED)

        # Assert SG invariance explicitly
        assert np.array_equal(
            tw_sub["T_ru_sg_iso0"].to_numpy(), tw_unnorm["T_ru_sg_iso0"].to_numpy()
        )
        assert np.array_equal(
            tw_sub["T_en_sg_iso0"].to_numpy(), tw_unnorm["T_en_sg_iso0"].to_numpy()
        )

        out["pre_audit_sensitivity"][tid] = {
            "plural_normalization_affects_R_or_G": False,
            "v12_plus_spool_valve_fam": {
                "isolated_0": boot_R(pf_sp_vf, ""),
                "isolated_sp": boot_R(pf_sp_vf, "_sp"),
            },
            "v12_plus_spool_own_fam": {
                "isolated_0": boot_R(pf_sp_own, ""),
            },
            "G_v12": g_v12,
            "G_plus_spool": g_plus,
            "M_v12": m_v12,
            "M_unnorm_plurals": m_unnorm,
            "M_unnorm_plus_spool": m_unnorm_spool,
        }

    return out


def compute_power_stage(data: dict) -> dict:
    from scipy import stats

    def tost_power_norm(se: float, delta: float, alpha: float, mu: float = 0.0) -> float:
        z = stats.norm.ppf(1.0 - alpha)
        lo = -delta + z * se
        hi = delta - z * se
        if hi <= lo:
            return 0.0
        return float(stats.norm.cdf((hi - mu) / se) - stats.norm.cdf((lo - mu) / se))

    def tost_power_t(se: float, delta: float, alpha: float, df: int, mu: float = 0.0) -> float:
        tc = stats.t.ppf(1.0 - alpha, df)
        q = (np.arange(0.5, 1000.0)) / 1000.0
        s_ratio = np.sqrt(stats.chi2.ppf(q, df) / df)
        lo = -delta + tc * se * s_ratio
        hi = delta - tc * se * s_ratio
        valid = hi > lo
        p = np.zeros_like(s_ratio)
        p[valid] = stats.norm.cdf((hi[valid] - mu) / se) - stats.norm.cdf((lo[valid] - mu) / se)
        return float(p.mean())

    def min_margin_tost(se: float, alpha: float, df: int, target_power: float = 0.80) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if tost_power_t(se, mid, alpha, df, 0.0) < target_power:
                lo = mid
            else:
                hi = mid
        return hi

    def diff_mde_t(se: float, df: int, alpha: float = 0.05, target_power: float = 0.80) -> float:
        tc = stats.t.ppf(1.0 - alpha / 2.0, df)
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            ncp = mid / se
            pwr = float(1.0 - stats.nct.cdf(tc, df, ncp) + stats.nct.cdf(-tc, df, ncp))
            if pwr < target_power:
                lo = mid
            else:
                hi = mid
        return hi

    def ni_power_t(se: float, delta: float, df: int, alpha: float = 0.05, mu: float = 0.0) -> float:
        tc = stats.t.ppf(1.0 - alpha, df)
        return float(stats.nct.cdf(-tc, df, (mu - delta) / se))

    power_out = {}
    for tid in TOKENIZERS:
        power_out[tid] = {}
        for mode_name in ("isolated_0", "isolated_sp"):
            info = data["cluster_se_inputs"][tid][mode_name]
            N, K = info["N"], info["K"]
            df = K - 1
            se = info["se_boot"]

            # Cluster-bootstrap Monte Carlo check (centered to true R=1, i.e. mu=0)
            d_c = np.array(info["d_centered"], dtype=float)
            cl_idx = [np.array(ix, dtype=int) for ix in info["cluster_idx"]]
            rng = np.random.default_rng(MC_SEED)
            tc95 = stats.t.ppf(0.95, df)
            tc975 = stats.t.ppf(0.975, df)
            mc_pass90 = 0
            mc_pass95 = 0
            for _ in range(MC_REPS):
                pick = rng.integers(0, K, size=K)
                cl_s = [d_c[cl_idx[p]] for p in pick]
                all_d = np.concatenate(cl_s)
                m_hat = float(all_d.mean())
                n_tot = len(all_d)
                csums = np.array([(arr - m_hat).sum() for arr in cl_s])
                se_hat = math.sqrt((K / (K - 1)) * float(np.sum(csums ** 2)) / (n_tot ** 2))
                if (m_hat - tc95 * se_hat >= -DELTA) and (m_hat + tc95 * se_hat <= DELTA):
                    mc_pass90 += 1
                if (m_hat - tc975 * se_hat >= -DELTA) and (m_hat + tc975 * se_hat <= DELTA):
                    mc_pass95 += 1

            d80_90 = min_margin_tost(se, 0.05, df, 0.80)
            d80_95 = min_margin_tost(se, 0.025, df, 0.80)
            mde_d = diff_mde_t(se, df, 0.05, 0.80)

            power_out[tid][mode_name] = {
                "N": N,
                "K": K,
                "df": df,
                "se_boot": se,
                "se_cl": info["se_cl"],
                "tost_power_at_R1": {
                    "ci90_t": tost_power_t(se, DELTA, 0.05, df, 0.0),
                    "ci90_norm": tost_power_norm(se, DELTA, 0.05, 0.0),
                    "ci90_mc": mc_pass90 / MC_REPS,
                    "ci95_t": tost_power_t(se, DELTA, 0.025, df, 0.0),
                    "ci95_norm": tost_power_norm(se, DELTA, 0.025, 0.0),
                    "ci95_mc": mc_pass95 / MC_REPS,
                },
                "tost_power_at_R097": {
                    "ci90_t": tost_power_t(se, DELTA, 0.05, df, math.log(0.97)),
                    "ci95_t": tost_power_t(se, DELTA, 0.025, df, math.log(0.97)),
                },
                "min_equiv_margin_80": {
                    "ci90_ln": d80_90,
                    "ci90_pct_pos": (math.exp(d80_90) - 1.0) * 100.0,
                    "ci90_bounds": [math.exp(-d80_90), math.exp(d80_90)],
                    "ci95_ln": d80_95,
                    "ci95_pct_pos": (math.exp(d80_95) - 1.0) * 100.0,
                    "ci95_bounds": [math.exp(-d80_95), math.exp(d80_95)],
                },
                "diff_mde_80_alpha05": {
                    "ln": mde_d,
                    "r_pos": math.exp(mde_d),
                    "r_neg": math.exp(-mde_d),
                    "pct_pos": (math.exp(mde_d) - 1.0) * 100.0,
                    "pct_neg": (1.0 - math.exp(-mde_d)) * 100.0,
                },
                "required_clusters_K80": {
                    "ci90": math.ceil(K * (d80_90 / DELTA) ** 2),
                    "ci95": math.ceil(K * (d80_95 / DELTA) ** 2),
                },
                "one_sided_ni_power_at_R1": {
                    "alpha05": ni_power_t(se, DELTA, df, 0.05, 0.0),
                    "alpha025": ni_power_t(se, DELTA, df, 0.025, 0.0),
                },
                "t975_times_se": float(tc975 * se),
            }
    return power_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--power-only", action="store_true", help="Compute scipy TOST power/MDE from saved JSON")
    args = parser.parse_args()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    if not args.power_only:
        data = run_data_stage()
        try:
            import scipy  # noqa: F401
            data["tost_power_mde"] = compute_power_stage(data)
            data.pop("cluster_se_inputs", None)
        except ImportError:
            print("scipy not found in this interpreter; saved cluster_se_inputs. Run with --power-only in a scipy env.")
        OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {OUT_JSON}")
    else:
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        data["tost_power_mde"] = compute_power_stage(data)
        data.pop("cluster_se_inputs", None)
        OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Updated {OUT_JSON} with exact scipy TOST power/MDE and removed raw cluster_se_inputs.")

    # Print crisp verification summary
    if "tost_power_mde" in data:
        print("\n=== SUMMARY ===")
        for tid in TOKENIZERS:
            lsm = data["leading_space_mechanism"][tid]
            sen = data["pre_audit_sensitivity"][tid]
            print(f"\n[{tid}]")
            for m in ("isolated_0", "isolated_sp"):
                r = lsm[m]
                p = data["tost_power_mde"][tid][m]
                print(
                    f"  {m:11s}: R={r['R']:.4f} 90%={r['ci90'][0]:.4f}..{r['ci90'][1]:.4f} "
                    f"95%={r['ci95'][0]:.4f}..{r['ci95'][1]:.4f} SE={r['se_boot']:.4f} | "
                    f"TOST={p['tost_power_at_R1']['ci90_t']*100:.1f}%/{p['tost_power_at_R1']['ci95_t']*100:.1f}% "
                    f"(MC {p['tost_power_at_R1']['ci90_mc']*100:.1f}%) | "
                    f"d80={p['min_equiv_margin_80']['ci90_ln']:.3f}/{p['min_equiv_margin_80']['ci95_ln']:.3f} | "
                    f"MDE={p['diff_mde_80_alpha05']['ln']:.3f} | "
                    f"K80={p['required_clusters_K80']['ci90']}/{p['required_clusters_K80']['ci95']} | "
                    f"NI={p['one_sided_ni_power_at_R1']['alpha05']*100:.1f}%"
                )
            sp = sen["v12_plus_spool_valve_fam"]["isolated_0"]
            sp_s = sen["v12_plus_spool_valve_fam"]["isolated_sp"]
            sp_own = sen["v12_plus_spool_own_fam"]["isolated_0"]
            mr0 = data["monolingual_ratios"][tid]["isolated_0"]
            mrsp = data["monolingual_ratios"][tid]["isolated_sp"]
            um = data["unmatched_28_comparison"][tid]
            fr = data["frequency_subsample_112"][tid]
            print(
                f"  +spool(N=132,K={sp['K']}): R0={sp['R']:.4f} [{sp['ci95'][0]:.4f}; {sp['ci95'][1]:.4f}] | "
                f"own(K={sp_own['K']}): [{sp_own['ci95'][0]:.4f}; {sp_own['ci95'][1]:.4f}] | "
                f"Rsp={sp_s['R']:.4f} [{sp_s['ci95'][0]:.4f}; {sp_s['ci95'][1]:.4f}]"
            )
            print(
                f"  monolingual: iso0 RU={mr0['RU_tech_over_ctrl_geo']:.4f} EN={mr0['EN_tech_over_ctrl_geo']:.4f} | "
                f"isosp RU={mrsp['RU_tech_over_ctrl_geo']:.4f} EN={mrsp['EN_tech_over_ctrl_geo']:.4f}"
            )
            print(
                f"  unmatched(28): G={um['G_unmatched_iso0']:.4f} vs matched(131)={um['G_matched_iso0']:.4f} | "
                f"N=112 R_raw={fr['R_raw_N112']:.4f} vs R_adj_freq={fr['R_adj_freq_N112']:.4f}"
            )
            print(
                f"  M: v1.2={sen['M_v12']['M']:+.4f} {sen['M_v12']['ci95']} | "
                f"unnorm={sen['M_unnorm_plurals']['M']:+.4f} {sen['M_unnorm_plurals']['ci95']} | "
                f"unnorm+spool={sen['M_unnorm_plus_spool']['M']:+.4f} {sen['M_unnorm_plus_spool']['ci95']}"
            )
        print("\nTable I family reconciliation:", data["table1_family_reconciliation"])
        mc = data["leading_space_mechanism"]["o200k_base"]["mean_change_pct"]
        print(
            f"\no200k_base mean token shifts (iso0 -> isosp): "
            f"EN_ctrl={mc['EN_ctrl']:+.1f}%, EN_tech={mc['EN_tech']:+.1f}%, "
            f"RU_ctrl={mc['RU_ctrl']:+.1f}%, RU_tech={mc['RU_tech']:+.1f}%"
        )


if __name__ == "__main__":
    main()
