"""Модуль чисельних методів та оптимізації на основі бібліотек SciPy та NumPy."""

import numpy as np
from scipy import integrate, interpolate, optimize


class NumericalSolver:
    """Клас для виконання апроксимації, інтерполяції, інтегрування, оптимізації та розв'язання систем."""

    def __init__(self, x_data: np.ndarray, y_data: np.ndarray):
        self._x = np.asarray(x_data, dtype=float)
        self._y = np.asarray(y_data, dtype=float)
        self._fitted_params = None
        self._spline = None

    @staticmethod
    def damping_model(x: np.ndarray, a: float, b: float, omega: float, c: float) -> np.ndarray:
        """Параметрична модель затухаючих коливань: f(x) = a * exp(-b*x) * cos(omega*x) + c."""
        return a * np.exp(-b * x) * np.cos(omega * x) + c

    @staticmethod
    def rosenbrock_2d(xy: np.ndarray) -> float:
        """Тестова нелінійна функція Розенброка двох змінних для 2D-оптимізації."""
        x, y = xy
        return (1.0 - x) ** 2 + 100.0 * (y - x ** 2) ** 2

    @staticmethod
    def nonlinear_system(xy: np.ndarray) -> list:
        """Система нелінійних рівнянь:
        1) x^2 + y^2 - 4 = 0
        2) exp(x) + y - 2 = 0
        """
        x, y = xy
        return [
            x ** 2 + y ** 2 - 4.0,
            np.exp(x) + y - 2.0
        ]

    def fit_curve(self, p0: list = None) -> dict:
        """Нелінійна апроксимація експериментальних даних методом найменших квадратів (curve_fit)."""
        if p0 is None:
            p0 = [4.0, 0.2, 1.5, 1.5]
        try:
            params, cov = optimize.curve_fit(
                self.damping_model, self._x, self._y, p0=p0, maxfev=10000
            )
        except RuntimeError as exc:
            raise RuntimeError(f"Не вдалося знайти збіжну апроксимацію: {exc}") from exc

        self._fitted_params = params
        y_pred = self.damping_model(self._x, *params)
        residuals = self._y - y_pred
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        ss_res = float(np.sum(residuals ** 2))
        ss_tot = float(np.sum((self._y - np.mean(self._y)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

        return {
            "params": {
                "a": round(float(params[0]), 5),
                "b": round(float(params[1]), 5),
                "omega": round(float(params[2]), 5),
                "c": round(float(params[3]), 5),
            },
            "rmse": round(rmse, 5),
            "r2": round(float(r2), 5),
            "y_pred": y_pred,
            "residuals": residuals,
        }

    def build_spline(self, num_points: int = 300) -> dict:
        """Кубічна сплайн-інтерполяція (scipy.interpolate.CubicSpline)."""
        self._spline = interpolate.CubicSpline(self._x, self._y)
        x_dense = np.linspace(self._x.min(), self._x.max(), num_points)
        y_spline = self._spline(x_dense)
        return {
            "x_dense": x_dense,
            "y_spline": y_spline,
            "spline_min": round(float(np.min(y_spline)), 5),
            "spline_max": round(float(np.max(y_spline)), 5),
        }

    def integrate_model(self, a_lim: float, b_lim: float) -> dict:
        """Чисельне інтегрування апроксимованої моделі на відрізку [a_lim, b_lim] (quad і simpson)."""
        if a_lim >= b_lim:
            raise ValueError("Нижня межа інтегрування повинна бути меншою за верхню.")
        if self._fitted_params is None:
            self.fit_curve()

        p = self._fitted_params
        quad_val, quad_err = integrate.quad(
            lambda t: self.damping_model(t, *p), a_lim, b_lim
        )

        # Порівняння з методом Сімпсона на табличних даних у межах інтервалу
        mask = (self._x >= a_lim) & (self._x <= b_lim)
        simpson_val = None
        if np.sum(mask) >= 3:
            simpson_val = float(integrate.simpson(y=self._y[mask], x=self._x[mask]))

        return {
            "interval": [float(a_lim), float(b_lim)],
            "quad_value": round(float(quad_val), 6),
            "quad_abs_error": float(f"{quad_err:.3e}"),
            "simpson_discrete_value": round(simpson_val, 6) if simpson_val is not None else None,
        }

    def optimize_1d_model(self, bounds: tuple) -> dict:
        """Пошук мінімуму та максимуму апроксимованої функції на заданому інтервалі."""
        if bounds[0] >= bounds[1]:
            raise ValueError("Ліва межа інтервалу оптимізації повинна бути меншою за праву.")
        if self._fitted_params is None:
            self.fit_curve()

        p = self._fitted_params
        res_min = optimize.minimize_scalar(
            lambda t: self.damping_model(t, *p), bounds=bounds, method="bounded"
        )
        res_max = optimize.minimize_scalar(
            lambda t: -self.damping_model(t, *p), bounds=bounds, method="bounded"
        )

        return {
            "bounds": [float(bounds[0]), float(bounds[1])],
            "x_min": round(float(res_min.x), 5),
            "f_min": round(float(res_min.fun), 5),
            "x_max": round(float(res_max.x), 5),
            "f_max": round(float(-res_max.fun), 5),
        }

    def optimize_2d_rosenbrock(self, x0: list = None, method: str = "BFGS") -> dict:
        """Оптимізація 2D-функції Розенброка за допомогою scipy.optimize.minimize зі збереженням траєкторії."""
        if x0 is None:
            x0 = [-1.2, 1.5]
        valid_methods = {"BFGS", "Nelder-Mead", "Powell", "L-BFGS-B"}
        if method not in valid_methods:
            raise ValueError(f"Непідтримуваний метод '{method}'. Доступні: {sorted(valid_methods)}")

        trajectory = [np.array(x0, dtype=float)]

        def callback(xk):
            trajectory.append(np.array(xk, dtype=float))

        res = optimize.minimize(
            self.rosenbrock_2d, x0=np.array(x0, dtype=float), method=method, callback=callback
        )
        return {
            "method": method,
            "start_point": [float(x0[0]), float(x0[1])],
            "opt_point": [round(float(res.x[0]), 6), round(float(res.x[1]), 6)],
            "f_opt": float(f"{res.fun:.3e}"),
            "iterations": int(res.nit),
            "success": bool(res.success),
            "trajectory": np.array(trajectory),
        }

    def solve_nonlinear_system(self, x0: list = None) -> dict:
        """Розв'язання системи нелінійних рівнянь за допомогою scipy.optimize.root (метод Гібріда)."""
        if x0 is None:
            x0 = [0.5, 1.5]
        res = optimize.root(self.nonlinear_system, x0=np.array(x0, dtype=float), method="hybr")
        if not res.success:
            raise RuntimeError(f"Система рівнянь не зійшлася: {res.message}")

        residual_norm = float(np.linalg.norm(self.nonlinear_system(res.x)))
        return {
            "initial_guess": [float(x0[0]), float(x0[1])],
            "solution": [round(float(res.x[0]), 6), round(float(res.x[1]), 6)],
            "residual_norm": float(f"{residual_norm:.3e}"),
            "success": bool(res.success),
        }