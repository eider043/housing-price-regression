from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score
import numpy as np
import joblib
import os

MODELS = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1),
    "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
}

def train_all(X_train, y_train, cv=5):
    """
    Entrena todos los modelos con validacion cruzada.
    Retorna dict con modelos entrenados y scores CV.
    """
    os.makedirs("../models", exist_ok=True)
    results = {}

    for name, model in MODELS.items():
        scores = cross_val_score(
            model, X_train, y_train,
            cv=cv, scoring="r2"
        )
        model.fit(X_train, y_train)
        joblib.dump(model, f"../models/{name.replace(' ', '_').lower()}.pkl")

        results[name] = {
            "model": model,
            "cv_r2_mean": scores.mean(),
            "cv_r2_std": scores.std()
        }
        print(f"{name:25s} | CV R2: {scores.mean():.4f} (+/- {scores.std():.4f})")

    return results