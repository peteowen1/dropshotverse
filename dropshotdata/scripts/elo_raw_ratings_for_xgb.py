"""XGBoost feature-build helper (issue 26).

READ-ONLY reuse of elo_baseline.py's logic: load_matches()/prepare()/
run_elo()'s core loop are copied here verbatim (not imported, not edited in
place in elo_baseline.py) so this script can emit the RAW per-side overall
and surface Elo ratings pre-match (needed to build overall-Elo-diff and
surface-Elo-diff features for XGBoost) - elo_eval_predictions.parquet only
carries the final blended p_winner, which collapses that distinction.

This file does NOT touch elo_baseline.py or hierarchical_model.py, per the
task brief's explicit instruction (another agent may be concurrently editing
elo_baseline.py).

Verification strategy: replicate the exact blend-grid selection and decay=0.3
arm elo_baseline.py already picked, then confirm this script's own p_winner
(recomputed from the raw overall+surface ratings the same way run_elo() does)
matches the frozen elo_eval_predictions.parquet's p_winner on the tour-level
eval rows to high precision, before trusting the raw ratings for anything.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import os

import _common
import age_decay_projection as adp
SURFACE_OWN_EXPECTATION = os.environ.get("DSV_SURFACE_OWN_EXPECTATION", "1") != "0"
ARCHIVE = _common.RAW / "github"
EVAL_YEARS = (2024, 2025)

K_BASE, K_SHAPE, K_MIN = 250.0, 0.4, 16.0
START = 1500.0
SURFACES = ("Hard", "Clay", "Grass", "Carpet")

ROUND_RANK: dict[str, int] = {
    "Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3, "Q5": 4,
    "ER": 5,
    "R128": 6, "R64": 7, "R32": 8, "R16": 9,
    "QF": 10, "RR": 11, "SF": 12,
    "F": 13, "BR": 13,
}
QUAL_ROUNDS = {"Q1", "Q2", "Q3", "Q4", "Q5", "ER"}
MAIN_ROUNDS = {"R128", "R64", "R32", "R16", "QF", "RR", "SF", "F", "BR"}

LAYOFF_PERIOD = 500.0
LAYOFF_GRACE = 120.0
LAYOFF_POWER = 1.5


def log(m: str) -> None:
    print(m, flush=True)


def round_rank(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.strip()
    normalized = normalized.where(normalized != "f", "F")
    ranks = normalized.map(ROUND_RANK)
    unknown = ranks.isna()
    if unknown.any():
        bad_vals = sorted(normalized[unknown].unique())
        warnings.warn(
            f"prepare(): {int(unknown.sum())} row(s) have round value(s) "
            f"{bad_vals} not in ROUND_RANK", stacklevel=2)
    return ranks


def load_matches() -> pd.DataFrame:
    frames = []
    for tour in ("atp", "wta"):
        pats = [f"{tour}_matches_[0-9]*.csv",
                f"{tour}_matches_qual_chall_[0-9]*.csv",
                f"{tour}_matches_qual_itf_[0-9]*.csv"]
        for pat in pats:
            for p in sorted((ARCHIVE / tour).glob(pat)):
                try:
                    df = pd.read_csv(p, low_memory=False)
                except Exception:
                    continue
                if not len(df):
                    continue
                df["tour"] = tour
                df["level_file"] = ("tour" if "qual" not in p.name else "lower")
                frames.append(df[["tour", "level_file", "tourney_date", "tourney_level",
                                  "surface", "score", "best_of", "round",
                                  "winner_id", "loser_id", "winner_name", "loser_name"]])
    return pd.concat(frames, ignore_index=True)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df["date"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d", errors="coerce")
    df = df[~df["date"].isna()]
    df["surface"] = df["surface"].astype(str).str.strip().str.title()
    df.loc[~df["surface"].isin(SURFACES), "surface"] = "Unknown"
    for side in ("winner", "loser"):
        df[f"{side}_uid"] = df["tour"] + ":" + df[f"{side}_id"].astype("Int64").astype(str)
    bad = df["winner_uid"].str.contains("<NA>") | df["loser_uid"].str.contains("<NA>")
    df = df[~bad]
    sc = df["score"].astype(str)
    bad = sc.str.contains(r"RET|W/O|DEF|ABD|Walkover|Def\.", case=False, na=False) | (sc.str.strip() == "")
    df = df[~bad]
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)
    df["_round_rank"] = round_rank(df["round"])
    df = df.sort_values(["date", "_round_rank"], kind="mergesort", na_position="last").reset_index(drop=True)
    df = df.drop(columns=["_round_rank"])
    return df


def k_factor(n: int) -> float:
    return max(K_MIN, K_BASE / ((n + 5) ** K_SHAPE))


def layoff_decay(
    rating: float,
    days_gap: float,
    decay: float = 0.3,
    *,
    tour: str = "atp",
    age_last: float | None = None,
    age_now: float | None = None,
    mu_bar_elo: float | None = None,
    alpha_lag: float = adp.M6_ELOLAG_ALPHA,
    mode: str = adp.DEFAULT_MODE,
    zero_drift: bool = True,
) -> float:
    """M6_EloLag / hybrid layoff decay projection.

    Preserves `decay <= 0.0` as an exact no-op for ablations. When `decay > 0.0`:
      - If `mu_bar_elo` is supplied, applies exact prediction-time `M6_EloLag`
        (`layoff_decayed + alpha_lag * (mu(age_now) - mu_bar_elo)`), including active
        players at `days_gap == 0.0`.
      - Otherwise delegates to `age_decay_projection.project_elo_as_of` for forward
        projection over `days_gap > 0.0` with graceful missing-DOB fallback (`delta = 0.0`).
    """
    if decay <= 0.0:
        return float(rating)
    if mu_bar_elo is not None:
        return adp.project_elo_lag_as_of(
            float(rating),
            float(days_gap),
            tour=tour,
            age_now=age_now,
            mu_bar_elo=mu_bar_elo,
            alpha_lag=alpha_lag,
            mode=mode,
        )
    if days_gap <= 0.0:
        return float(rating)
    return adp.project_elo_as_of(
        float(rating),
        float(days_gap),
        tour=tour,
        age_last=age_last,
        age_now=age_now,
        alpha_age=alpha_lag,
        mode=mode,
        zero_drift=zero_drift,
    )


def run_elo_raw(
    df: pd.DataFrame,
    blend: float,
    decay: float,
    dob_days: dict[str, int] | None = None,
    mode: str = adp.DEFAULT_MODE,
    alpha_lag: float = adp.M6_ELOLAG_ALPHA,
    return_state: bool = False,
):
    """Same as elo_baseline.run_elo() but ALSO records the four pre-match raw
    ratings (winner-overall, loser-overall, winner-surface, loser-surface) so
    overall-diff and surface-diff can be built separately downstream.

    Implements strictly OOS-proven `M6_EloLag` (`alpha_lag = 1.0` default):
      - Underlying Elo states (`overall`, `surf`) stay **zero-drift**: inside the
        loop ONLY pure OU layoff decay applies (all-surface `last_all` gap), and
        Elo updates use `p_state` (zero in-loop age injection).
      - Tracks each player's Elo-gain-weighted effective age-curve baseline
        `mu_bar_o` (overall) and `mu_bar_s` (surface), updated alongside Elo with
        matching effective learning rate `eta = min(0.5, K * p * (1 - p) * ln(10)/400)`.
      - At prediction time, emits `elo_pred = max(ELO_FLOOR, elo_state + alpha_lag * (mu(age_now) - mu_bar_elo))`
        with graceful `0.0` fallback when DOB is absent, preserving the exact 19-column
        parquet schema.
    """
    overall: dict[str, float] = {}
    surf: dict[tuple[str, str], float] = {}
    mu_bar_o: dict[str, float] = {}
    mu_bar_s: dict[tuple[str, str], float] = {}
    n_all: dict[str, int] = {}
    n_surf: dict[tuple[str, str], int] = {}
    last_all: dict[str, int] = {}

    if dob_days is None and decay > 0.0:
        dob_days = adp.load_dob_days_map(ARCHIVE)
    elif dob_days is None:
        dob_days = {}

    days = (df["date"] - pd.Timestamp("1970-01-01")).dt.days.values
    tours = df["tour"].astype(str).str.lower().values if "tour" in df.columns else np.full(len(df), "atp")

    n = len(df)
    preds = np.empty(n)
    ro_w_arr = np.empty(n); ro_l_arr = np.empty(n)
    rs_w_arr = np.empty(n); rs_l_arr = np.empty(n)
    nw_arr = np.empty(n, dtype=np.int64); nl_arr = np.empty(n, dtype=np.int64)
    nsw_arr = np.empty(n, dtype=np.int64); nsl_arr = np.empty(n, dtype=np.int64)

    inv_year = 1.0 / adp.DAYS_PER_YEAR
    layoff_only_fn = adp.layoff_decay_only
    curve_atp = adp.AGE_CURVES["atp"]
    curve_wta = adp.AGE_CURVES["wta"]
    elo_scale = adp.ELO_TO_LOGIT
    eta_cap = adp.ELOLAG_ETA_CAP
    elo_floor = adp.ELO_FLOOR
    use_lag = (decay > 0.0) and (float(alpha_lag) > 0.0)
    a_lag = float(alpha_lag)
    is_m6 = str(mode or adp.DEFAULT_MODE).strip().lower() == "m6"
    m6_grace_days = adp.M6_PARAMS["grace_yr"] * adp.DAYS_PER_YEAR

    for idx, (w, l, s, day, t) in enumerate(zip(df["winner_uid"].values,
                                                df["loser_uid"].values,
                                                df["surface"].values,
                                                days,
                                                tours)):
        w_seen = w in overall
        l_seen = l in overall
        ws_seen = (w, s) in surf
        ls_seen = (l, s) in surf
        ro_w = overall[w] if w_seen else START
        ro_l = overall[l] if l_seen else START
        rs_w = surf[(w, s)] if ws_seen else START
        rs_l = surf[(l, s)] if ls_seen else START

        dob_w = dob_days.get(w)
        dob_l = dob_days.get(l)
        age_w = (day - dob_w) * inv_year if dob_w is not None else None
        age_l = (day - dob_l) * inv_year if dob_l is not None else None
        if age_w is not None and not (12.0 <= age_w <= 90.0):
            age_w = None
        if age_l is not None and not (12.0 <= age_l <= 90.0):
            age_l = None

        # 1. Pure layoff OU decay ONLY inside the zero-drift Elo state loop
        if decay > 0.0:
            if w_seen:
                gap_w = day - last_all.get(w, day)
                if gap_w > 0 and (not is_m6 or gap_w > m6_grace_days):
                    ro_w = layoff_only_fn(ro_w, gap_w, mode=mode, elo_floor=elo_floor)
                    for sf_k in SURFACES:
                        key_ws = (w, sf_k)
                        if key_ws in surf:
                            surf[key_ws] = layoff_only_fn(surf[key_ws], gap_w, mode=mode, elo_floor=elo_floor)
                    if ws_seen:
                        rs_w = surf[(w, s)]
            if l_seen:
                gap_l = day - last_all.get(l, day)
                if gap_l > 0 and (not is_m6 or gap_l > m6_grace_days):
                    ro_l = layoff_only_fn(ro_l, gap_l, mode=mode, elo_floor=elo_floor)
                    for sf_k in SURFACES:
                        key_ls = (l, sf_k)
                        if key_ls in surf:
                            surf[key_ls] = layoff_only_fn(surf[key_ls], gap_l, mode=mode, elo_floor=elo_floor)
                    if ls_seen:
                        rs_l = surf[(l, s)]

        # 2. Prediction-time M6_EloLag shift (ZERO age drift injected into underlying Elo state!)
        curve = curve_wta if t == "wta" else curve_atp
        mu_w = curve.eval(age_w) if age_w is not None else None
        mu_l = curve.eval(age_l) if age_l is not None else None

        if use_lag:
            if w_seen and mu_w is not None and w in mu_bar_o:
                dw_o = a_lag * (mu_w - mu_bar_o[w])
                mb_ws = mu_bar_s.get((w, s))
                dw_s = a_lag * (mu_w - mb_ws) if mb_ws is not None else dw_o
            else:
                dw_o = 0.0
                dw_s = 0.0
            if l_seen and mu_l is not None and l in mu_bar_o:
                dl_o = a_lag * (mu_l - mu_bar_o[l])
                mb_ls = mu_bar_s.get((l, s))
                dl_s = a_lag * (mu_l - mb_ls) if mb_ls is not None else dl_o
            else:
                dl_o = 0.0
                dl_s = 0.0

            ro_w_pred = max(elo_floor, ro_w + dw_o)
            ro_l_pred = max(elo_floor, ro_l + dl_o)
            rs_w_pred = max(elo_floor, rs_w + dw_s)
            rs_l_pred = max(elo_floor, rs_l + dl_s)
        else:
            ro_w_pred = ro_w
            ro_l_pred = ro_l
            rs_w_pred = rs_w
            rs_l_pred = rs_l

        diff_pred = (1.0 - blend) * (ro_w_pred - ro_l_pred) + blend * (rs_w_pred - rs_l_pred)
        diff_pred_c = -4000.0 if diff_pred < -4000.0 else (4000.0 if diff_pred > 4000.0 else diff_pred)
        p_w_pred = 1.0 / (1.0 + 10.0 ** (-diff_pred_c / 400.0))

        preds[idx] = p_w_pred
        ro_w_arr[idx] = ro_w_pred; ro_l_arr[idx] = ro_l_pred
        rs_w_arr[idx] = rs_w_pred; rs_l_arr[idx] = rs_l_pred
        nw = n_all.get(w, 0); nl = n_all.get(l, 0)
        nsw = n_surf.get((w, s), 0); nsl = n_surf.get((l, s), 0)
        nw_arr[idx] = nw; nl_arr[idx] = nl
        nsw_arr[idx] = nsw; nsl_arr[idx] = nsl

        # 3. Clean zero-drift Elo state update using p_state (so underlying pool has ZERO age drift)
        if use_lag:
            diff_state = (1.0 - blend) * (ro_w - ro_l) + blend * (rs_w - rs_l)
            diff_state_c = -4000.0 if diff_state < -4000.0 else (4000.0 if diff_state > 4000.0 else diff_state)
            p_o_upd = 1.0 / (1.0 + 10.0 ** (-diff_state_c / 400.0))
        else:
            p_o_upd = p_w_pred

        kw, kl = k_factor(nw), k_factor(nl)
        err_o = 1.0 - p_o_upd
        overall[w] = ro_w + kw * err_o
        overall[l] = ro_l - kl * err_o
        n_all[w] = nw + 1
        n_all[l] = nl + 1
        last_all[w] = day
        last_all[l] = day

        # The surface rating updates against ITS OWN expectation, not the
        # blended one. Found 2026-09-09 by walking one row: with blend=0.0
        # the old update used overall Elo's p_w, so once overall Elo already
        # expected the result the surface rating barely moved - Alcaraz won
        # 20 straight hard-court matches (Jan-Mar 2026) and rs went 1580 to
        # 1634; Musetti sat at 1160 on hard. rs was a cumulative residual
        # against overall Elo, not a surface rating (corr with ro across the
        # US Open field: 0.26), and elo_surface_diff fed the shipped model.
        # DSV_SURFACE_OWN_EXPECTATION=0 reproduces the old (residual) column
        # exactly, for ablation and for regenerating the parquet the shipped
        # model was trained on.
        if SURFACE_OWN_EXPECTATION:
            diff_s = rs_w - rs_l
            diff_s_c = -4000.0 if diff_s < -4000.0 else (4000.0 if diff_s > 4000.0 else diff_s)
            p_s_upd = 1.0 / (1.0 + 10.0 ** (-diff_s_c / 400.0))
        else:
            p_s_upd = p_o_upd
        ksw, ksl = k_factor(nsw), k_factor(nsl)
        err_s = 1.0 - p_s_upd
        surf[(w, s)] = rs_w + ksw * err_s
        surf[(l, s)] = rs_l - ksl * err_s
        n_surf[(w, s)] = nsw + 1
        n_surf[(l, s)] = nsl + 1

        # 4. Update Elo-gain-weighted age-curve lag baselines mu_bar_o & mu_bar_s
        pq_o = p_o_upd * (1.0 - p_o_upd) * elo_scale
        pq_s = p_s_upd * (1.0 - p_s_upd) * elo_scale
        if mu_w is not None:
            if w in mu_bar_o:
                eta_wo = kw * pq_o
                if eta_wo > eta_cap:
                    eta_wo = eta_cap
                mu_bar_o[w] += eta_wo * (mu_w - mu_bar_o[w])
            else:
                mu_bar_o[w] = mu_w
            key_ws = (w, s)
            if key_ws in mu_bar_s:
                eta_ws = ksw * pq_s
                if eta_ws > eta_cap:
                    eta_ws = eta_cap
                mu_bar_s[key_ws] += eta_ws * (mu_w - mu_bar_s[key_ws])
            else:
                mu_bar_s[key_ws] = mu_w
        if mu_l is not None:
            if l in mu_bar_o:
                eta_lo = kl * pq_o
                if eta_lo > eta_cap:
                    eta_lo = eta_cap
                mu_bar_o[l] += eta_lo * (mu_l - mu_bar_o[l])
            else:
                mu_bar_o[l] = mu_l
            key_ls = (l, s)
            if key_ls in mu_bar_s:
                eta_ls = ksl * pq_s
                if eta_ls > eta_cap:
                    eta_ls = eta_cap
                mu_bar_s[key_ls] += eta_ls * (mu_l - mu_bar_s[key_ls])
            else:
                mu_bar_s[key_ls] = mu_l

    out = df.copy()
    out["p_winner_recomputed"] = preds
    out["ro_winner"] = ro_w_arr; out["ro_loser"] = ro_l_arr
    out["rs_winner"] = rs_w_arr; out["rs_loser"] = rs_l_arr
    out["n_all_winner"] = nw_arr; out["n_all_loser"] = nl_arr
    out["n_surf_winner"] = nsw_arr; out["n_surf_loser"] = nsl_arr
    if return_state:
        return out, {
            "overall": overall,
            "surf": surf,
            "mu_bar_o": mu_bar_o,
            "mu_bar_s": mu_bar_s,
            "n_all": n_all,
            "n_surf": n_surf,
            "last_all": last_all,
        }
    return out


def state_to_snapshot_df(state: dict[str, dict], max_date: str | None = None) -> pd.DataFrame:
    """Convert `run_elo_raw(..., return_state=True)` state dict into a compact per-player DataFrame."""
    overall = state["overall"]
    surf = state["surf"]
    mu_bar_o = state["mu_bar_o"]
    mu_bar_s = state["mu_bar_s"]
    n_all = state["n_all"]
    last_all = state["last_all"]
    rows = []
    for uid, ro_val in overall.items():
        tour = uid.split(":", 1)[0].lower() if ":" in uid else ""
        mb_o = mu_bar_o.get(uid)
        rows.append({
            "uid": uid,
            "tour": tour,
            "elo_state_overall": float(ro_val),
            "elo_state_hard": float(surf[(uid, "Hard")]) if (uid, "Hard") in surf else np.nan,
            "elo_state_clay": float(surf[(uid, "Clay")]) if (uid, "Clay") in surf else np.nan,
            "elo_state_grass": float(surf[(uid, "Grass")]) if (uid, "Grass") in surf else np.nan,
            "mu_bar_elo": float(mb_o) if mb_o is not None else np.nan,
            "mu_bar_hard": float(mu_bar_s[(uid, "Hard")]) if (uid, "Hard") in mu_bar_s else np.nan,
            "mu_bar_clay": float(mu_bar_s[(uid, "Clay")]) if (uid, "Clay") in mu_bar_s else np.nan,
            "mu_bar_grass": float(mu_bar_s[(uid, "Grass")]) if (uid, "Grass") in mu_bar_s else np.nan,
            "n_prior": int(n_all.get(uid, 0)),
            "last_match_day": int(last_all.get(uid, 0)),
            "snapshot_max_date": max_date,
        })
    return pd.DataFrame(rows)


def score(p: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.log(p).mean())


if __name__ == "__main__":
    log("loading archive...")
    raw = load_matches()
    df = prepare(raw)
    ev = df["date"].dt.year.isin(EVAL_YEARS)
    log(f"kept {len(df):,} rows, eval window {int(ev.sum()):,}")

    # Replicate elo_baseline.py's blend grid selection (decay=0) on the
    # ALL-levels eval metric, exactly as the frozen script did, to recover
    # which blend value b it selected (not persisted anywhere else).
    log("\n=== blend grid (decay=0), for verification only ===")
    best_b, best_ll = None, np.inf
    for blend in (0.0, 0.5, 0.7, 1.0):
        fitted = run_elo_raw(df, blend, 0.0)
        ll = score(fitted.loc[ev, "p_winner_recomputed"].values)
        log(f"  blend={blend}: ALL logloss={ll:.6f}")
        if ll < best_ll:
            best_ll, best_b = ll, blend
    log(f"selected blend b={best_b} (logloss {best_ll:.6f})")

    # Now the decay=0.3 arm elo_baseline.py actually wrote to the parquet.
    log("\n=== decay=0.3 arm (the one actually written to elo_eval_predictions.parquet) ===")
    fitted_final = run_elo_raw(df, best_b, 0.3)

    # ---- verify against the frozen parquet on tour-level eval rows
    frozen = pd.read_parquet(_common.DD / "elo_eval_predictions.parquet")
    frozen_tour = frozen[frozen["level_file"] == "tour"][
        ["date", "tour", "winner_uid", "loser_uid", "p_winner"]]
    mine = fitted_final[(fitted_final["level_file"] == "tour") & ev][
        ["date", "tour", "winner_uid", "loser_uid", "p_winner_recomputed"]]
    chk = frozen_tour.merge(mine, on=["date", "tour", "winner_uid", "loser_uid"], how="inner")
    diff = (chk["p_winner"] - chk["p_winner_recomputed"]).abs()
    log(f"verification join: {len(chk):,} / {len(frozen_tour):,} frozen tour rows matched")
    log(f"max abs p_winner diff: {diff.max():.8f}, mean: {diff.mean():.8f}")
    if diff.max() > 1e-6:
        log("WARNING: recomputed p_winner does not match frozen parquet - "
            "raw ratings below should NOT be trusted until this is resolved.")
    else:
        log("OK: exact match (within float noise) - raw ratings verified faithful.")

    out_cols = ["date", "tour", "level_file", "surface", "round", "best_of",
                "winner_uid", "loser_uid", "winner_name", "loser_name",
                "ro_winner", "ro_loser", "rs_winner", "rs_loser",
                "n_all_winner", "n_all_loser", "n_surf_winner", "n_surf_loser",
                "p_winner_recomputed"]
    out_path = str(_common.SCRATCH / "elo_raw_ratings_full.parquet")
    fitted_final[out_cols].to_parquet(out_path, compression="snappy")
    log(f"\nwrote {out_path} ({len(fitted_final):,} rows, all levels/years - caller should "
        f"filter to eval years / tour level as needed)")
