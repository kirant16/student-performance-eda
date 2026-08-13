"""
Student performance: exploratory analysis + baseline regression.

Predicts final exam score from study habits and prior performance.
Run:  python src/analysis.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to file, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "students.csv"
OUT = ROOT / "figures"
RANDOM_STATE = 42


def make_dataset(n: int = 400, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a synthetic but plausible dataset so the repo runs anywhere."""
    rng = np.random.default_rng(seed)
    hours = rng.gamma(shape=4.0, scale=1.4, size=n).round(1)
    attendance = np.clip(rng.normal(82, 11, n), 40, 100).round(1)
    prior_score = np.clip(rng.normal(65, 13, n), 20, 100).round(1)
    sleep = np.clip(rng.normal(7.0, 1.1, n), 3.5, 10).round(1)

    noise = rng.normal(0, 5.5, n)
    final = (
        18.0
        + 2.6 * hours
        + 0.22 * attendance
        + 0.45 * prior_score
        + 1.1 * sleep
        + noise
    )
    return pd.DataFrame(
        {
            "study_hours_per_week": hours,
            "attendance_pct": attendance,
            "prior_score": prior_score,
            "sleep_hours": sleep,
            "final_score": np.clip(final, 0, 100).round(1),
        }
    )


def load_data() -> pd.DataFrame:
    if DATA.exists():
        return pd.read_csv(DATA)
    df = make_dataset()
    DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA, index=False)
    print(f"Generated dataset -> {DATA.relative_to(ROOT)}")
    return df


def explore(df: pd.DataFrame) -> None:
    print("\n--- Shape ---")
    print(df.shape)
    print("\n--- Summary statistics ---")
    print(df.describe().round(2).to_string())
    print("\n--- Missing values ---")
    print(df.isna().sum().to_string())
    print("\n--- Correlation with final_score ---")
    corr = df.corr(numeric_only=True)["final_score"].drop("final_score")
    print(corr.sort_values(ascending=False).round(3).to_string())

    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, col in zip(axes, ["study_hours_per_week", "attendance_pct", "prior_score"]):
        ax.scatter(df[col], df["final_score"], s=14, alpha=0.55, edgecolors="none")
        ax.set_xlabel(col.replace("_", " "))
        ax.set_ylabel("final score")
        ax.set_title(f"final_score vs {col}")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "scatter_matrix.png", dpi=130)
    plt.close(fig)
    print(f"\nSaved plot -> figures/scatter_matrix.png")


def model(df: pd.DataFrame) -> None:
    features = [c for c in df.columns if c != "final_score"]
    X, y = df[features], df["final_score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    reg = LinearRegression().fit(X_train, y_train)
    preds = reg.predict(X_test)

    print("\n--- Held-out test performance ---")
    print(f"R^2  : {r2_score(y_test, preds):.3f}")
    print(f"MAE  : {mean_absolute_error(y_test, preds):.2f} points")

    print("\n--- Learned coefficients ---")
    coefs = pd.Series(reg.coef_, index=features).sort_values(ascending=False)
    print(coefs.round(3).to_string())
    print(f"intercept: {reg.intercept_:.2f}")

    baseline_mae = mean_absolute_error(y_test, np.full_like(y_test, y_train.mean()))
    print(f"\nMean-prediction baseline MAE: {baseline_mae:.2f}")
    print(f"Improvement over baseline   : {baseline_mae - mean_absolute_error(y_test, preds):.2f} points")


if __name__ == "__main__":
    frame = load_data()
    explore(frame)
    model(frame)
