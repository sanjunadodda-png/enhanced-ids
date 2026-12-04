"""Train-only categorical encoding and mean-range normalization."""

import numpy as np
import pandas as pd


class MeanRangePreprocessor:
    """
    Encode categorical columns and apply (x - mean) / (max - min).

    All medians, category columns, means, and ranges are learned from the
    training partition only and then reused for validation and test rows.
    """

    def __init__(self) -> None:
        self.input_columns_: list[str] = []
        self.numeric_columns_: list[str] = []
        self.categorical_columns_: list[str] = []
        self.numeric_medians_: pd.Series | None = None
        self.categorical_fill_: dict[str, str] = {}
        self.dummy_columns_: list[str] = []
        self.feature_names_: list[str] = []
        self.means_: pd.Series | None = None
        self.ranges_: pd.Series | None = None

    @staticmethod
    def _numeric_ratio(series: pd.Series) -> float:
        non_missing = series.notna()
        if not non_missing.any():
            return 1.0
        converted = pd.to_numeric(series[non_missing], errors="coerce")
        return float(converted.notna().mean())

    def _encode(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        frame.columns = [str(column) for column in frame.columns]
        frame = frame.reindex(columns=self.input_columns_)

        numeric = pd.DataFrame(index=frame.index)
        if self.numeric_columns_:
            numeric = frame[self.numeric_columns_].apply(
                pd.to_numeric, errors="coerce"
            )
            numeric = numeric.replace([np.inf, -np.inf], np.nan)
            numeric = numeric.fillna(self.numeric_medians_)

        categorical = pd.DataFrame(index=frame.index)
        if self.categorical_columns_:
            categorical = frame[self.categorical_columns_].copy()
            for column in self.categorical_columns_:
                categorical[column] = (
                    categorical[column]
                    .fillna(self.categorical_fill_[column])
                    .astype(str)
                )
            categorical = pd.get_dummies(
                categorical,
                prefix=self.categorical_columns_,
                dtype=float,
            )
            categorical = categorical.reindex(
                columns=self.dummy_columns_, fill_value=0.0
            )

        encoded = pd.concat([numeric, categorical], axis=1)
        return encoded.reindex(columns=self.feature_names_, fill_value=0.0)

    def fit(self, frame: pd.DataFrame) -> "MeanRangePreprocessor":
        if frame.empty:
            raise ValueError("Cannot fit preprocessing on an empty table.")

        frame = frame.copy()
        frame.columns = [str(column) for column in frame.columns]
        self.input_columns_ = list(frame.columns)

        for column in self.input_columns_:
            if self._numeric_ratio(frame[column]) >= 0.85:
                self.numeric_columns_.append(column)
            else:
                self.categorical_columns_.append(column)

        if self.numeric_columns_:
            numeric = frame[self.numeric_columns_].apply(
                pd.to_numeric, errors="coerce"
            )
            numeric = numeric.replace([np.inf, -np.inf], np.nan)
            self.numeric_medians_ = numeric.median().fillna(0.0)
            numeric = numeric.fillna(self.numeric_medians_)
        else:
            self.numeric_medians_ = pd.Series(dtype=float)
            numeric = pd.DataFrame(index=frame.index)

        if self.categorical_columns_:
            categorical = frame[self.categorical_columns_].copy()
            for column in self.categorical_columns_:
                modes = categorical[column].dropna().astype(str).mode()
                fill_value = str(modes.iloc[0]) if not modes.empty else "__missing__"
                self.categorical_fill_[column] = fill_value
                categorical[column] = (
                    categorical[column].fillna(fill_value).astype(str)
                )
            categorical = pd.get_dummies(
                categorical,
                prefix=self.categorical_columns_,
                dtype=float,
            )
            self.dummy_columns_ = list(categorical.columns)
        else:
            categorical = pd.DataFrame(index=frame.index)
            self.dummy_columns_ = []

        encoded = pd.concat([numeric, categorical], axis=1)
        self.feature_names_ = list(encoded.columns)
        self.means_ = encoded.mean()
        self.ranges_ = (encoded.max() - encoded.min()).replace(0.0, 1.0)
        self.ranges_ = self.ranges_.fillna(1.0)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if self.means_ is None or self.ranges_ is None:
            raise RuntimeError("Call fit() before transform().")
        encoded = self._encode(frame)
        normalized = (encoded - self.means_) / self.ranges_
        normalized = normalized.replace([np.inf, -np.inf], 0.0).fillna(0.0)
        return normalized.to_numpy(dtype=np.float32)

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        self.fit(frame)
        return self.transform(frame)

    def get_feature_names(self) -> list[str]:
        if not self.feature_names_:
            raise RuntimeError("Call fit() before requesting feature names.")
        return list(self.feature_names_)
