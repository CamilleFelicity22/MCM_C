import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except Exception as exc:  # pragma: no cover - runtime dependency
    raise ImportError("需要安装 xgboost：pip install xgboost") from exc


WEEK_SCORE_RE = re.compile(r"^week(\d+)_judge(\d+)_score$")


@dataclass
class Config:
    n_samples: int = 4000
    total_votes_mean: float = 10_000_000
    total_votes_std: float = 1_500_000
    dirichlet_conc: float = 200.0
    random_seed: int = 42
    n_bootstrap: int = 200


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df.replace("N/A", np.nan)


def parse_elim_week(result_text: str) -> int | None:
    if not isinstance(result_text, str):
        return None
    match = re.search(r"Week\s+(\d+)", result_text)
    if not match:
        return None
    if "Eliminated" in result_text or "Withdrew" in result_text or "Injured" in result_text:
        return int(match.group(1))
    return None


def extract_week_numbers(columns: list[str]) -> list[int]:
    weeks = set()
    for col in columns:
        match = WEEK_SCORE_RE.match(col)
        if match:
            weeks.add(int(match.group(1)))
    return sorted(weeks)


def build_weekly_table(df: pd.DataFrame) -> pd.DataFrame:
    week_cols = [c for c in df.columns if WEEK_SCORE_RE.match(c)]
    weeks = extract_week_numbers(week_cols)

    rows = []
    for _, row in df.iterrows():
        for w in weeks:
            cols = [c for c in week_cols if c.startswith(f"week{w}_")]
            scores = pd.to_numeric(row[cols], errors="coerce")
            total = scores.sum(skipna=True)
            num = scores.count()
            if num == 0:
                total = np.nan
            avg = total / num if num > 0 else np.nan
            rows.append(
                {
                    "celebrity_name": row["celebrity_name"],
                    "season": int(row["season"]),
                    "week": w,
                    "total_judge_score": total,
                    "avg_judge_score": avg,
                    "num_judges": num,
                    "placement": row.get("placement"),
                    "results": row.get("results"),
                }
            )
    weekly = pd.DataFrame(rows)
    weekly["active"] = weekly["total_judge_score"] > 0
    return weekly


def add_features(weekly: pd.DataFrame) -> pd.DataFrame:
    weekly = weekly.copy()
    weekly.sort_values(["season", "celebrity_name", "week"], inplace=True)

    weekly["elim_week_result"] = weekly["results"].apply(parse_elim_week)
    last_active = (
        weekly[weekly["active"]]
        .groupby(["season", "celebrity_name"])["week"]
        .max()
        .rename("last_active_week")
    )
    weekly = weekly.merge(last_active, on=["season", "celebrity_name"], how="left")
    weekly["elim_week"] = weekly["elim_week_result"].fillna(weekly["last_active_week"])

    weekly["week_score_rank"] = (
        weekly[weekly["active"]]
        .groupby(["season", "week"])["total_judge_score"]
        .rank(ascending=False, method="average")
    )

    weekly["cum_score"] = (
        weekly.groupby(["season", "celebrity_name"])["total_judge_score"]
        .cumsum()
    )
    weekly["cum_avg_score"] = (
        weekly.groupby(["season", "celebrity_name"])["avg_judge_score"]
        .expanding()
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )
    weekly["score_delta"] = (
        weekly.groupby(["season", "celebrity_name"])["total_judge_score"]
        .diff()
        .fillna(0)
    )

    season_counts = (
        weekly[weekly["active"]]
        .groupby("season")["celebrity_name"]
        .nunique()
        .rename("season_contestants")
    )
    weekly = weekly.merge(season_counts, on="season", how="left")
    weekly["placement"] = pd.to_numeric(weekly["placement"], errors="coerce")

    # Popularity_Index：用“最终名次-当周评委排名”归一化，弱监督来自淘汰/最终名次
    weekly["popularity_index"] = (
        (weekly["placement"] - weekly["week_score_rank"]) / weekly["season_contestants"]
    )

    weekly["judge_spread"] = (
        weekly.groupby(["season", "week"])["total_judge_score"]
        .transform("std")
        .fillna(0.0)
    )
    weekly["missing_judges"] = weekly["num_judges"].max() - weekly["num_judges"]
    return weekly


def train_xgb(weekly: pd.DataFrame, seed: int = 42):
    train_df = weekly[weekly["active"]].copy()
    train_df = train_df[train_df["popularity_index"].notna()]

    feature_cols = [
        "total_judge_score",
        "avg_judge_score",
        "num_judges",
        "week_score_rank",
        "cum_score",
        "cum_avg_score",
        "score_delta",
        "week",
    ]

    X = train_df[feature_cols].fillna(0.0)
    y = train_df["popularity_index"].astype(float)

    seasons = train_df["season"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(seasons)
    split = int(len(seasons) * 0.8)
    train_seasons = set(seasons[:split])
    train_mask = train_df["season"].isin(train_seasons)
    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[~train_mask], y[~train_mask]

    model = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=seed,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    full_X = weekly[feature_cols].fillna(0.0)
    weekly = weekly.copy()
    weekly["popularity_pred"] = model.predict(full_X)
    return model, weekly[["season", "week", "celebrity_name", "popularity_pred"]], feature_cols


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    exp = np.exp(x)
    return exp / exp.sum()


def method_for_season(season: int) -> str:
    if season <= 2 or season >= 28:
        return "rank"
    return "percent"


def compute_eliminations(weekly: pd.DataFrame) -> dict[tuple[int, int], list[str]]:
    elim = (
        weekly[weekly["active"]]
        .loc[
            weekly["week"] == weekly["elim_week_result"],
            ["season", "week", "celebrity_name"],
        ]
        .groupby(["season", "week"])["celebrity_name"]
        .apply(list)
        .to_dict()
    )
    return elim


def rank_elimination(judge_scores: np.ndarray, votes: np.ndarray, k: int) -> set[int]:
    judge_rank = pd.Series(judge_scores).rank(ascending=False, method="average").values
    fan_rank = pd.Series(votes).rank(ascending=False, method="average").values
    sum_rank = judge_rank + fan_rank
    worst = np.argsort(sum_rank)[::-1][:k]
    return set(worst)


def percent_elimination(judge_scores: np.ndarray, votes: np.ndarray, k: int) -> set[int]:
    judge_pct = judge_scores / max(judge_scores.sum(), 1e-9)
    fan_pct = votes / max(votes.sum(), 1e-9)
    total_pct = judge_pct + fan_pct
    worst = np.argsort(total_pct)[:k]
    return set(worst)


def sample_votes_for_week(
    judge_scores: pd.Series,
    names: list[str],
    vote_shares: np.ndarray,
    n_samples: int,
    total_votes_mean: float,
    total_votes_std: float,
    dirichlet_conc: float,
    elim_names: set[str],
    method: str,
    rng: np.random.Generator,
):
    alpha = np.maximum(vote_shares * dirichlet_conc, 1e-6)

    totals = rng.normal(total_votes_mean, total_votes_std, size=n_samples)
    totals = np.clip(totals, 1.0, None)
    shares = rng.dirichlet(alpha, size=n_samples)
    votes = shares * totals[:, None]

    if len(elim_names) == 0:
        return votes

    judge_vals = judge_scores.values.astype(float)
    elim_idx = set(names.index(nm) for nm in elim_names if nm in names)

    feasible = []
    for i in range(n_samples):
        v = votes[i]
        if method == "percent":
            worst = percent_elimination(judge_vals, v, len(elim_idx))
        else:
            worst = rank_elimination(judge_vals, v, len(elim_idx))
        if worst == elim_idx:
            feasible.append(v)

    if len(feasible) == 0:
        return votes
    return np.vstack(feasible)


def bootstrap_mean_intervals(
    votes: np.ndarray, n_bootstrap: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    n = votes.shape[0]
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = votes[idx].mean(axis=1)
    low = np.quantile(boot_means, 0.1, axis=0)
    high = np.quantile(boot_means, 0.9, axis=0)
    return low, high


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    x_rank = pd.Series(x).rank(method="average").to_numpy()
    y_rank = pd.Series(y).rank(method="average").to_numpy()
    if np.std(x_rank) == 0 or np.std(y_rank) == 0:
        return 0.0
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def estimate_votes(weekly: pd.DataFrame, pred: pd.DataFrame, cfg: Config):
    rng = np.random.default_rng(cfg.random_seed)
    merged = weekly.merge(pred, on=["season", "week", "celebrity_name"], how="left")
    merged["popularity_pred"] = merged["popularity_pred"].fillna(0.0)

    elim_map = compute_eliminations(merged)
    outputs = []
    uncertainty_rows = []
    consistency_rows = []
    uncertainty_by_celebrity = []

    for (season, week), group in merged[merged["active"]].groupby(["season", "week"]):
        group = group.copy()
        group.sort_values("celebrity_name", inplace=True)

        # popularity_index 越负代表粉丝更偏好 => 取相反数做 softmax
        popularity = -group["popularity_pred"].values
        shares = softmax(popularity)

        method = method_for_season(int(season))
        elim_names = set(elim_map.get((season, week), []))

        judge_scores = group["total_judge_score"]
        feasible_votes = sample_votes_for_week(
            judge_scores=judge_scores,
            names=group["celebrity_name"].tolist(),
            vote_shares=shares,
            n_samples=cfg.n_samples,
            total_votes_mean=cfg.total_votes_mean,
            total_votes_std=cfg.total_votes_std,
            dirichlet_conc=cfg.dirichlet_conc,
            elim_names=elim_names,
            method=method,
            rng=rng,
        )

        vote_mean = feasible_votes.mean(axis=0)
        vote_low = np.quantile(feasible_votes, 0.1, axis=0)
        vote_high = np.quantile(feasible_votes, 0.9, axis=0)
        cv = feasible_votes.std(axis=0) / np.maximum(vote_mean, 1.0)
        boot_low, boot_high = bootstrap_mean_intervals(
            feasible_votes, cfg.n_bootstrap, rng
        )

        for i, row in group.reset_index(drop=True).iterrows():
            outputs.append(
                {
                    "season": season,
                    "week": week,
                    "celebrity_name": row["celebrity_name"],
                    "method": method,
                    "popularity_pred": group["popularity_pred"].iloc[i],
                    "vote_share_mean": shares[i],
                    "vote_mean": vote_mean[i],
                    "vote_low_10": vote_low[i],
                    "vote_high_90": vote_high[i],
                    "boot_low_10": boot_low[i],
                    "boot_high_90": boot_high[i],
                    "cv": cv[i],
                }
            )

            uncertainty_by_celebrity.append(
                {
                    "season": season,
                    "week": week,
                    "celebrity_name": row["celebrity_name"],
                    "interval_width": vote_high[i] - vote_low[i],
                    "cv": cv[i],
                }
            )

        uncertainty_rows.append(
            {
                "season": season,
                "week": week,
                "mean_interval_width": float(np.mean(vote_high - vote_low)),
                "mean_cv": float(np.mean(cv)),
                "feasible_samples": len(feasible_votes),
                "judge_spread": float(group["judge_spread"].iloc[0]),
                "mean_missing_judges": float(group["missing_judges"].mean()),
                "contestant_count": int(group.shape[0]),
                "method": method,
            }
        )

        if len(elim_names) > 0:
            judge_vals = judge_scores.values.astype(float)
            if method == "percent":
                worst_idx = percent_elimination(judge_vals, vote_mean, len(elim_names))
            else:
                worst_idx = rank_elimination(judge_vals, vote_mean, len(elim_names))
            pred_elim = {group["celebrity_name"].iloc[i] for i in worst_idx}

            # 排名相关性：预测票数排名 vs 最终名次
            week_placement = group["placement"].fillna(group["placement"].max())
            spearman = spearman_corr(-vote_mean, week_placement.to_numpy())

            consistency_rows.append(
                {
                    "season": season,
                    "week": week,
                    "elim_count": len(elim_names),
                    "match_elim": int(pred_elim == elim_names),
                    "hit_rate": len(pred_elim.intersection(elim_names)) / len(elim_names),
                    "rank_corr": spearman,
                }
            )

    return (
        pd.DataFrame(outputs),
        pd.DataFrame(uncertainty_rows),
        pd.DataFrame(consistency_rows),
        pd.DataFrame(uncertainty_by_celebrity),
    )


def summarize_uncertainty_by_celebrity(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("celebrity_name")[["interval_width", "cv"]]
        .agg(["mean", "max"])
        .reset_index()
    )


def explain_uncertainty_drivers(weekly_uncertainty: pd.DataFrame) -> pd.DataFrame:
    features = weekly_uncertainty[
        ["judge_spread", "mean_missing_judges", "contestant_count"]
    ].fillna(0.0)
    target = weekly_uncertainty["mean_interval_width"].values

    try:
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(
            n_estimators=200, random_state=42, min_samples_leaf=3
        )
        model.fit(features, target)
        importances = model.feature_importances_
        return pd.DataFrame(
            {
                "feature": features.columns,
                "importance": importances,
            }
        ).sort_values("importance", ascending=False)
    except Exception:
        corrs = []
        for col in features.columns:
            if np.std(features[col]) == 0:
                corr = 0.0
            else:
                corr = float(np.corrcoef(features[col], target)[0, 1])
            corrs.append({"feature": col, "corr_with_interval_width": corr})
        return pd.DataFrame(corrs).sort_values("corr_with_interval_width", ascending=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="2026_MCM_Problem_C_Data.csv",
        help="Path to MCM data CSV",
    )
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--n_samples", type=int, default=4000)
    parser.add_argument("--total_votes_mean", type=float, default=10_000_000)
    parser.add_argument("--total_votes_std", type=float, default=1_500_000)
    parser.add_argument("--dirichlet_conc", type=float, default=200.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_bootstrap", type=int, default=200)
    args = parser.parse_args()

    cfg = Config(
        n_samples=args.n_samples,
        total_votes_mean=args.total_votes_mean,
        total_votes_std=args.total_votes_std,
        dirichlet_conc=args.dirichlet_conc,
        random_seed=args.seed,
        n_bootstrap=args.n_bootstrap,
    )

    data_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    weekly = build_weekly_table(df)
    weekly = add_features(weekly)
    _, pred, _ = train_xgb(weekly, seed=cfg.random_seed)

    votes_df, uncertainty_df, consistency_df, uncertainty_by_celeb = estimate_votes(
        weekly, pred, cfg
    )

    votes_df.to_csv(out_dir / "task1_vote_estimates.csv", index=False)
    uncertainty_df.to_csv(out_dir / "task1_uncertainty_season_week.csv", index=False)
    consistency_df.to_csv(out_dir / "task1_consistency_metrics.csv", index=False)

    celeb_summary = summarize_uncertainty_by_celebrity(uncertainty_by_celeb)
    celeb_summary.to_csv(out_dir / "task1_uncertainty_by_celebrity.csv", index=False)
    uncertainty_by_celeb.to_csv(out_dir / "task1_uncertainty_by_week.csv", index=False)

    driver_df = explain_uncertainty_drivers(uncertainty_df)
    driver_df.to_csv(out_dir / "task1_uncertainty_drivers.csv", index=False)

    print("已输出：")
    print(out_dir / "task1_vote_estimates.csv")
    print(out_dir / "task1_uncertainty_season_week.csv")
    print(out_dir / "task1_uncertainty_by_celebrity.csv")
    print(out_dir / "task1_uncertainty_by_week.csv")
    print(out_dir / "task1_uncertainty_drivers.csv")
    print(out_dir / "task1_consistency_metrics.csv")


if __name__ == "__main__":
    main()
