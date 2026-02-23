from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, OrdinalEncoder
from app.schemas.preprocess import PreprocessPlan, ColumnPlan

class Preprocessor:

    def __init__(self, plan: PreprocessPlan):
        self.plan = plan
        self._preprocessor: ColumnTransformer
        self._feature_names: list[str]
        self._drop_row_cols: list[str] = []
        self._drop_cols: set[str] = []

    def _build(self, df: pd.DataFrame) -> ColumnTransformer:
        transformers = []

        for col, cp in self.plan.columns.items():
            if col not in df.columns:
                continue
            if cp.null_strategy == "drop_row":
                self._drop_row_cols.append(col)
            if cp.null_strategy == "drop_col":
                self._drop_cols.add(col)

            steps = []
            imp = self._make_imputer(cp)
            if imp is not None:
                steps.append(("immputer", imp))
            
            t = cp.transform
            if t == "standardize":
                steps.append(("scaler", StandardScaler()))
            elif t == "minmax":
                steps.append(("minmax", MinMaxScaler()))
            elif t == "onehot":
                steps.append(("onehot", OneHotEncoder()))
            elif t == "ordinal":
                steps.append(("ordinal", OrdinalEncoder()))
            elif t == "none":
                pass
            else:
                raise ValueError(f"Unknown transform {t} for {col}")
            
            transformers.append((col, Pipeline(steps), [col]))
        
        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False
        )
    
    def _make_imputer(self, cp: ColumnPlan) -> SimpleImputer | None:
        ns = cp.null_strategy
        if ns is None:
            return None
        if ns == "mean":
            return SimpleImputer(strategy="mean")
        if ns == "median":
            return SimpleImputer(strategy="median")
        if ns == "mode":
            return SimpleImputer(strategy="most_frequent")
        if ns == "fill_value":
            return SimpleImputer(strategy="constant", fill_value=cp.fill_value)
        # drop_row/drop_col are handled outside the column pipeline
        if ns in ("drop_row", "drop_col"):
            return None
        raise ValueError(f"Unknown null_strategy '{ns}'")
    
    def _apply_dataset_policies(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()

        #drop rows
        if self._drop_row_cols:
            work = work.dropna(subset=self._drop_row_cols)
        
        #drop cols
        if self._drop_cols:
            work = work.drop(columns=self._drop_cols)
        
        return work
    
    def fit(self, df: pd.DataFrame):
        if self.plan.target_col and self.plan.target_col not in df.columns:
            raise ValueError(f"Target col '{self.plan.target_col}' not found")
        
        self._preprocessor = self._build(df)
        
        working_df = self._apply_dataset_policies(df)

        X_df = working_df.drop(columns=[self.plan.target_col]) if self.plan.target_col else working_df
        self._preprocessor.fit(X_df)

        try:
            self._feature_names = list(self._preprocessor.get_feature_names_out())
        except Exception:
            self._feature_names = None
        
        return self
    
    def transform(self, df: pd.DataFrame):
        if self._preprocessor is None:
            raise RuntimeError("Call fit() before transform().")
        work = self._apply_dataset_policies(df)
        X_df = work.drop(columns = [self.plan.target_col] if self.plan.target_col else work)

        return self._preprocessor.transform(X_df)
    
    def fit_transform(self, df: pd.DataFrame):
        return self.fit(df).transform(df)

    def feature_names(self):
        if self._feature_names is None:
            raise RuntimeError("feature_names not available. Run Fit First.")   
        return self._feature_names

    def preprocessor(self):
        if self.preprocessor is None:
            raise RuntimeError("Call fit() first.")
        return self._preprocessor 