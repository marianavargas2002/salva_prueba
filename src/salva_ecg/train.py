import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from salva_ecg.features import CATEGORICAS, NUMERICAS

RANDOM_STATE = 42


def construir_preprocesador() -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERICAS),
        ("cat", categorical_pipeline, CATEGORICAS),
    ])


def obtener_variantes(scale_pos_weight: float) -> dict:
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "xgboost": XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
        ),
    }


def _calcular_metricas(pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = pipeline.predict(X_test)
    y_proba_anormal = pipeline.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label=1),
        "recall": recall_score(y_test, y_pred, pos_label=1),
        "f1": f1_score(y_test, y_pred, pos_label=1),
        "roc_auc": roc_auc_score(y_test, y_proba_anormal),
    }


def entrenar_y_registrar(
    nombre: str,
    estimator,
    preprocesador: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    pipeline = Pipeline([("preprocesador", preprocesador), ("modelo", estimator)])

    with mlflow.start_run(run_name=nombre):
        pipeline.fit(X_train, y_train)
        metricas = _calcular_metricas(pipeline, X_test, y_test)

        mlflow.log_param("modelo", nombre)
        mlflow.log_params(estimator.get_params())
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("n_train", len(X_train))
        mlflow.log_param("n_test", len(X_test))
        mlflow.log_metrics(metricas)
        mlflow.sklearn.log_model(pipeline, name="model")

    return {"nombre": nombre, **metricas}


def obtener_grids() -> dict:
    return {
        "random_forest_grid_search": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {
                "modelo__n_estimators": [100, 200],
                "modelo__max_depth": [None, 10],
                "modelo__min_samples_split": [2, 5],
            },
        ),
        "xgboost_grid_search": (
            XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss"),
            {
                "modelo__n_estimators": [100, 200],
                "modelo__max_depth": [3, 5],
                "modelo__learning_rate": [0.05, 0.1],
            },
        ),
    }


def entrenar_con_grid_search(
    nombre: str,
    estimator,
    param_grid: dict,
    preprocesador: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: int = 5,
    scoring: str = "f1",
) -> dict:
    pipeline = Pipeline([("preprocesador", preprocesador), ("modelo", estimator)])
    grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring=scoring, n_jobs=-1)

    with mlflow.start_run(run_name=nombre):
        grid.fit(X_train, y_train)
        metricas = _calcular_metricas(grid.best_estimator_, X_test, y_test)

        mlflow.set_tag("tipo", "grid_search")
        mlflow.log_param("modelo", nombre)
        mlflow.log_param("cv_folds", cv)
        mlflow.log_param("scoring", scoring)
        mlflow.log_params({f"best_{k}": v for k, v in grid.best_params_.items()})
        mlflow.log_metric("best_cv_score", grid.best_score_)
        mlflow.log_metrics({f"test_{k}": v for k, v in metricas.items()})

    return {"nombre": nombre, "best_params": grid.best_params_, "best_cv_score": grid.best_score_, **metricas}


def _sugerir_params_xgboost(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 400),
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
    }


def entrenar_con_optuna(
    nombre: str,
    preprocesador: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    scale_pos_weight: float,
    n_trials: int = 30,
    cv: int = 5,
) -> dict:
    """Optimiza hiperparámetros de XGBoost maximizando recall (clase Anormal=1).

    Enfoque clínico: en un tamizaje de ECG, no detectar un caso Anormal
    (falso negativo) es más costoso que una falsa alarma, por eso se
    optimiza recall en vez de f1/accuracy.
    """
    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)

    def objetivo(trial: optuna.Trial) -> float:
        params = _sugerir_params_xgboost(trial)
        estimator = XGBClassifier(
            **params,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
        )
        pipeline = Pipeline([("preprocesador", preprocesador), ("modelo", estimator)])
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv_splitter, scoring="recall", n_jobs=-1)
        return scores.mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objetivo, n_trials=n_trials, show_progress_bar=False)

    mejor_estimator = XGBClassifier(
        **study.best_params,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
    )
    pipeline_final = Pipeline([("preprocesador", preprocesador), ("modelo", mejor_estimator)])

    with mlflow.start_run(run_name=nombre):
        pipeline_final.fit(X_train, y_train)
        metricas = _calcular_metricas(pipeline_final, X_test, y_test)

        mlflow.set_tag("tipo", "optuna_recall")
        mlflow.log_param("modelo", nombre)
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_param("cv_folds", cv)
        mlflow.log_param("scoring", "recall")
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_cv_recall", study.best_value)
        mlflow.log_metrics({f"test_{k}": v for k, v in metricas.items()})
        mlflow.log_table(study.trials_dataframe(), artifact_file="optuna_trials.json")
        mlflow.sklearn.log_model(pipeline_final, name="model")

    return {"nombre": nombre, "best_params": study.best_params, "best_cv_recall": study.best_value, **metricas}
