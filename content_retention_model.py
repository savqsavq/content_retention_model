import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import json
import random
from utils.metrics import evaluate_model
from utils.plot_utils import plot_relationships, corr_plot

def build_dataset(n=150, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    df = pd.DataFrame({
        "duration_sec": np.random.randint(60, 1200, n),
        "intro_speed": np.random.uniform(0.8, 1.8, n),
        "topic_code": np.random.choice([1, 2, 3, 4], n),
        "replay_rate": np.random.uniform(0.05, 0.3, n),
        "energy_level": np.random.uniform(0.4, 1.0, n)
    })
    df["retention"] = (
        0.6
        + 0.00005 * (900 - df["duration_sec"])
        + 0.08 * (1.2 - df["intro_speed"])
        + 0.03 * df["energy_level"]
        - 0.02 * df["replay_rate"]
        + np.random.normal(0, 0.03, n)
    )
    df["retention"] = df["retention"].clip(0.3, 0.95)
    df["ctr"] = (
        0.04
        + 0.02 * df["energy_level"]
        + 0.01 * (1.5 - df["intro_speed"])
        + np.random.normal(0, 0.005, n)
    ).clip(0.01, 0.15)
    return df

def train_models(df):
    X = df[["duration_sec","intro_speed","topic_code","energy_level","replay_rate"]]
    y = df["retention"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

    models = {
        "linear": LinearRegression(),
        "ridge": Ridge(alpha=0.8),
        "lasso": Lasso(alpha=0.002)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate_model(y_test, preds)
        results[name] = metrics
        print(f"\n{name} model:")
        for k,v in metrics.items():
            print(f"{k:12} {round(v,4)}")

    return models["linear"]

def predict_example(m):
    ex = np.array([[300, 1.2, 2, 0.8, 0.1]])
    pred = m.predict(ex)[0]
    print("\npred retention for 5-min, mid-paced topic2:", round(pred,3))
    return pred

def run_analysis():
    df = build_dataset()
    print("dataset shape:", df.shape)
    corr_plot(df)
    m = train_models(df)
    predict_example(m)
    plot_relationships(df)
    export_summary(df, m)

def export_summary(df, model):
    coef = pd.Series(model.coef_, index=["duration_sec","intro_speed","topic_code","energy_level","replay_rate"])
    out = {
        "avg_retention": round(df.retention.mean(),3),
        "avg_ctr": round(df.ctr.mean(),3),
        "top_corrs": df.corr().retention.sort_values(ascending=False).head(6).to_dict(),
        "model_coefs": coef.round(4).to_dict()
    }
    with open("channel_metrics_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsummary exported")

if __name__ == "__main__":
    run_analysis()