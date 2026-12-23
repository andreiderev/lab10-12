"""Модуль для завантаження, валідації, очищення та експорту даних у форматах CSV і JSON."""

import json
import os
import numpy as np
import pandas as pd


class DataManager:
    """Клас для керування вхідними та вихідними даними проєкту."""

    def __init__(self, output_dir: str = "output"):
        self._output_dir = output_dir
        self._raw_df = None
        self._clean_df = None
        os.makedirs(self._output_dir, exist_ok=True)

    @property
    def output_dir(self) -> str:
        return self._output_dir

    @property
    def clean_data(self) -> pd.DataFrame:
        if self._clean_df is None:
            raise ValueError("Дані ще не завантажено або не очищено.")
        return self._clean_df

    def generate_sample_csv(self, filepath: str = "experiment_data.csv") -> str:
        """Генерує тестовий набір експериментальних даних (затухаючі коливання з шумом)."""
        rng = np.random.default_rng(42)
        x = np.linspace(0.0, 10.0, 25)
        y_true = 4.5 * np.exp(-0.25 * x) * np.cos(1.6 * x) + 1.8
        y_noisy = y_true + rng.normal(0.0, 0.18, size=len(x))
        df = pd.DataFrame({"x": np.round(x, 4), "y": np.round(y_noisy, 4)})
        df.to_csv(filepath, index=False, encoding="utf-8")
        return filepath

    def load_csv(self, filepath: str) -> pd.DataFrame:
        """Завантажує CSV-файл, перевіряє наявність стовпців x та y і очищує пропуски."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Файл '{filepath}' не знайдено.")

        try:
            df = pd.read_csv(filepath)
        except Exception as exc:
            raise ValueError(f"Некоректний формат CSV-файлу '{filepath}': {exc}") from exc

        required_cols = {"x", "y"}
        if not required_cols.issubset(df.columns):
            raise KeyError(
                f"У файлі відсутні обов'язкові стовпці {required_cols}. "
                f"Знайдено: {list(df.columns)}"
            )

        self._raw_df = df.copy()
        df["x"] = pd.to_numeric(df["x"], errors="coerce")
        df["y"] = pd.to_numeric(df["y"], errors="coerce")
        df = df.dropna(subset=["x", "y"]).drop_duplicates(subset=["x"]).sort_values("x")

        if len(df) < 4:
            raise ValueError("Для інтерполяції та апроксимації потрібно щонайменше 4 коректні точки.")

        self._clean_df = df.reset_index(drop=True)
        return self._clean_df

    def export_results_json(self, results: dict, filename: str = "results.json") -> str:
        """Зберігає підсумкові результати обчислень у форматі JSON."""
        path = os.path.join(self._output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)
        return path

    def export_table_csv(self, df: pd.DataFrame, filename: str = "processed_data.csv") -> str:
        """Експортує таблицю оброблених даних у форматі CSV."""
        path = os.path.join(self._output_dir, filename)
        df.to_csv(path, index=False, encoding="utf-8")
        return path