import joblib
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import optimize
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
import generate_data as cfg

FORMULA = "yield_pct ~ (temp_c + pressure_c + rf_power_c + gas_flow_c)**3"
NUM_COLS = cfg.CODED_NAMES
CAT_COLS = ["chamber", "fab"]

def analyse_experiment(table):
    doe = table[table["is_doe"]].copy()
    corners = doe[np.isclose(doe[NUM_COLS].abs(), 1).all(axis=1)].copy()
    if len(corners) < 16:
        raise ValueError("Insufficient DOE corner runs for four-factor analysis.")
    y, X = patsy.dmatrices(FORMULA, corners, return_type="dataframe")
    print("Design matrix size:", X.shape)
    print("Columns:", list(X.columns))
    model = smf.ols(FORMULA, data=corners).fit()
    print("R-squared:", round(model.rsquared, 3))
    anova = sm.stats.anova_lm(model, typ=2)
    anova["percentage"] = 100 * anova["sum_sq"] / anova["sum_sq"].sum()
    anova.to_csv(cfg.RES / "doe_anova.csv")
    print(anova.round(3))
    effects = pd.DataFrame({
        "effect": 2 * model.params,
        "t": model.tvalues,
        "p_value": model.pvalues
    }).drop(index="Intercept")
    effects["significant"] = effects["p_value"] < 0.05
    effects = effects.reindex(effects["t"].abs().sort_values(ascending=False).index)
    effects.to_csv(cfg.PROCESSED / "doe_effects.csv")
    print("\nLargest effects:")
    print(effects.head(8).round(3))
    return {
        "r2": model.rsquared,
        "significant_terms": list(effects.index[effects["significant"]])
    }

def make_model():
    prepare = ColumnTransformer([
        ("numeric", Pipeline([
            ("poly", PolynomialFeatures(degree=3, include_bias=False)),
            ("scale", StandardScaler())
        ]), NUM_COLS),
        ("category", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_COLS)
    ])
    return Pipeline([
        ("prepare", prepare),
        ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 25)))
    ])

def predict_yield(model, coded_values, chamber, fab):
    data = pd.DataFrame(coded_values, columns=NUM_COLS)
    data["chamber"] = chamber
    data["fab"] = fab
    return model.predict(data)

def find_best_setpoint(model, chamber, fab="FAB-N1", levels=11):
    values = np.linspace(-1, 1, levels)
    grid = np.array(np.meshgrid(values, values, values, values, indexing="ij")).reshape(4, -1).T
    predictions = predict_yield(model, grid, chamber, fab)
    best_index = predictions.argmax()
    start = grid[best_index]

    def minus_yield(x):
        return -predict_yield(model, x.reshape(1, 4), chamber, fab)[0]

    result = optimize.minimize(
        minus_yield,
        start,
        method="L-BFGS-B",
        bounds=[(-1, 1)] * 4
    )
    best = result.x if result.success and -result.fun > predictions.max() else start
    output = {"chamber": chamber}
    for name, value in zip(cfg.FACTOR_NAMES, best):
        output[name] = float(cfg.to_physical(name, value))
        output[name + "_c"] = float(value)
    output["predicted_yield"] = float(predict_yield(model, best.reshape(1, 4), chamber, fab)[0])
    output["nominal_yield"] = float(predict_yield(model, np.zeros((1, 4)), chamber, fab)[0])
    return output

def build_yield_model(table):
    X = table[NUM_COLS + CAT_COLS]
    y = table["yield_pct"]
    n_splits = min(5, table["lot_id"].nunique())
    if n_splits < 2:
        raise ValueError("At least two distinct lots are required for grouped cross-validation.")
    scores = cross_val_score(
        make_model(),
        X,
        y,
        groups=table["lot_id"],
        cv=GroupKFold(n_splits=n_splits),
        scoring="r2"
    )
    print("Cross-validation R-squared:", round(scores.mean(), 3))
    model = make_model()
    model.fit(X, y)
    joblib.dump(model, cfg.PROCESSED / "yield_model.joblib")
    results = [find_best_setpoint(model, chamber) for chamber in cfg.CHAMBERS]
    best = pd.DataFrame(results)
    best.round(3).to_csv(cfg.RES / "optimal_setpoints.csv", index=False)
    print("\nBest settings:")
    print(best.round(2))
    return {
        "cv_r2_mean": scores.mean(),
        "best_setpoints": best.round(3).to_dict("records")
    }

def main():
    cfg.make_folders()
    table = pd.read_csv(cfg.PROCESSED / "wafer_table.csv")
    doe_result = analyse_experiment(table)
    model_result = build_yield_model(table)
    cfg.save_summary("unit2", {**doe_result, **model_result})

if __name__ == "__main__":
    main()
