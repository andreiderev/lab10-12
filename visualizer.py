"""Модуль візуалізації результатів (Matplotlib) та автоматичного формування HTML-звіту."""

import os
import numpy as np
import matplotlib.pyplot as plt


class ResultVisualizer:
    """Клас для побудови графіків, їх збереження у PNG та генерації підсумкового HTML-звіту."""

    def __init__(self, output_dir: str = "output"):
        self._output_dir = output_dir
        os.makedirs(self._output_dir, exist_ok=True)

    def plot_approximation_and_interpolation(
        self, x_data, y_data, x_dense, y_spline, y_fit_dense, residuals, filename="chart1_approx_interp.png"
    ) -> str:
        """Графік 1: Експериментальні точки, кубічний сплайн, апроксимація та графік залишків."""
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(9.5, 6.8), gridspec_kw={"height_ratios": [2.4, 1]}, sharex=True
        )

        ax1.scatter(x_data, y_data, color="#1f77b4", s=45, zorder=4, label="Експериментальні дані")
        ax1.plot(x_dense, y_spline, linestyle="--", color="#2ca02c", linewidth=1.6, label="Кубічний сплайн (CubicSpline)")
        ax1.plot(x_dense, y_fit_dense, color="#d62728", linewidth=2.2, label="Апроксимація (curve_fit)")
        ax1.set_title("Інтерполяція та нелінійна апроксимація експериментальних даних (SciPy)", fontsize=12)
        ax1.set_ylabel("Значення y(x)", fontsize=10)
        ax1.grid(True, linestyle="--", alpha=0.55)
        ax1.legend(loc="upper right")

        ax2.axhline(0, color="black", linewidth=1.0)
        ax2.stem(x_data, residuals, linefmt="#ff7f0e", markerfmt="o", basefmt=" ")
        ax2.set_xlabel("Аргумент x", fontsize=10)
        ax2.set_ylabel("Залишки (y - y_fit)", fontsize=10)
        ax2.grid(True, linestyle="--", alpha=0.55)

        plt.tight_layout()
        path = os.path.join(self._output_dir, filename)
        plt.savefig(path, dpi=160)
        plt.close(fig)
        return path

    def plot_integration_and_extrema(
        self, x_dense, y_fit_dense, int_info, opt1d_info, filename="chart2_integration_extrema.png"
    ) -> str:
        """Графік 2: Чисельне інтегрування (зафарбована площа) та знайдені екстремуми функції."""
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        a_lim, b_lim = int_info["interval"]

        ax.plot(x_dense, y_fit_dense, color="#1f77b4", linewidth=2.2, label="Апроксимована модель f(x)")
        mask = (x_dense >= a_lim) & (x_dense <= b_lim)
        ax.fill_between(
            x_dense[mask], 0, y_fit_dense[mask],
            color="#1f77b4", alpha=0.22,
            label=f"Інтеграл на [{a_lim}, {b_lim}] = {int_info['quad_value']:.4f}"
        )

        ax.scatter(
            [opt1d_info["x_min"]], [opt1d_info["f_min"]],
            color="#d62728", s=70, zorder=5,
            label=f"Мінімум: ({opt1d_info['x_min']:.2f}, {opt1d_info['f_min']:.2f})"
        )
        ax.scatter(
            [opt1d_info["x_max"]], [opt1d_info["f_max"]],
            color="#2ca02c", s=70, zorder=5,
            label=f"Максимум: ({opt1d_info['x_max']:.2f}, {opt1d_info['f_max']:.2f})"
        )

        ax.axhline(0, color="gray", linewidth=0.9, linestyle=":")
        ax.set_title("Чисельне інтегрування (quad) та пошук екстремумів (minimize_scalar)", fontsize=12)
        ax.set_xlabel("Аргумент x", fontsize=10)
        ax.set_ylabel("f(x)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.55)
        ax.legend(loc="upper right")

        plt.tight_layout()
        path = os.path.join(self._output_dir, filename)
        plt.savefig(path, dpi=160)
        plt.close(fig)
        return path

    def plot_2d_optimization_and_system(
        self, opt2d_info, sys_info, rosenbrock_fn, filename="chart3_2d_opt_system.png"
    ) -> str:
        """Графік 3: Контурна карта 2D-оптимізації Розенброка (ліворуч) та система рівнянь (праворуч)."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

        gx = np.linspace(-1.6, 1.6, 200)
        gy = np.linspace(-0.5, 2.2, 200)
        X, Y = np.meshgrid(gx, gy)
        Z = rosenbrock_fn((X, Y))
        levels = np.logspace(-0.5, 3.3, 22)
        contour = ax1.contourf(X, Y, Z, levels=levels, cmap="viridis", alpha=0.85)
        fig.colorbar(contour, ax=ax1, label="f(x, y)")

        traj = opt2d_info["trajectory"]
        ax1.plot(traj[:, 0], traj[:, 1], "w-o", markersize=3.5, linewidth=1.5, label=f"Траєкторія ({opt2d_info['method']})")
        ax1.scatter([1.0], [1.0], color="#ff4444", marker="*", s=140, zorder=6, label="Глобальний мінімум (1, 1)")
        ax1.set_title("2D-оптимізація функції Розенброка", fontsize=11)
        ax1.set_xlabel("x")
        ax1.set_ylabel("y")
        ax1.legend(loc="lower right", fontsize=8.5)

        theta = np.linspace(0, 2 * np.pi, 300)
        ax2.plot(2 * np.cos(theta), 2 * np.sin(theta), color="#1f77b4", linewidth=2, label="x² + y² = 4")
        xs = np.linspace(-2.2, 1.5, 300)
        ys = 2.0 - np.exp(xs)
        ax2.plot(xs, ys, color="#ff7f0e", linewidth=2, label="exp(x) + y = 2")
        sx, sy = sys_info["solution"]
        ax2.scatter([sx], [sy], color="#d62728", s=80, zorder=5, label=f"Розв'язок ({sx:.3f}, {sy:.3f})")
        ax2.set_xlim(-2.4, 2.4)
        ax2.set_ylim(-2.4, 2.4)
        ax2.set_aspect("equal")
        ax2.set_title("Розв'язання системи нелінійних рівнянь (root)", fontsize=11)
        ax2.set_xlabel("x")
        ax2.set_ylabel("y")
        ax2.grid(True, linestyle="--", alpha=0.55)
        ax2.legend(loc="lower left", fontsize=8.5)

        plt.tight_layout()
        path = os.path.join(self._output_dir, filename)
        plt.savefig(path, dpi=160)
        plt.close(fig)
        return path

    def generate_html_report(self, summary: dict, chart_files: list, filename="summary_report.html") -> str:
        """Автоматично формує підсумковий HTML-звіт із таблицями результатів та графіками."""
        path = os.path.join(self._output_dir, filename)
        p = summary["curve_fit"]["params"]
        integ = summary["integration"]
        opt1 = summary["optimization_1d"]
        opt2 = summary["optimization_2d"]
        sys_res = summary["nonlinear_system"]

        img_tags = "\n".join(
            f'<div class="chart"><img src="{os.path.basename(cf)}" alt="{os.path.basename(cf)}"></div>'
            for cf in chart_files
        )

        html = f"""<!DOCTYPE html>
<html lang="uk">
<head>
<meta charset="UTF-8">
<title>Підсумковий звіт — SciPy Numerical Analysis (Варіант 13)</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 30px; color: #222; background: #fafafa; }}
  h1, h2 {{ color: #1b3a57; }}
  table {{ border-collapse: collapse; width: 100%; max-width: 820px; margin-bottom: 24px; background: #fff; }}
  th, td {{ border: 1px solid #ccc; padding: 8px 12px; text-align: left; }}
  th {{ background: #1b3a57; color: #fff; }}
  .chart img {{ max-width: 820px; width: 100%; border: 1px solid #ddd; margin: 12px 0; background: #fff; }}
</style>
</head>
<body>
  <h1>Автоматичний підсумковий звіт: Чисельні методи та оптимізація (SciPy)</h1>
  <h2>1. Зведені результати обчислень</h2>
  <table>
    <tr><th>Задача</th><th>Метод SciPy</th><th>Ключові результати</th></tr>
    <tr>
      <td>Нелінійна апроксимація</td>
      <td>scipy.optimize.curve_fit</td>
      <td>a={p['a']}, b={p['b']}, ω={p['omega']}, c={p['c']}; RMSE={summary['curve_fit']['rmse']}, R²={summary['curve_fit']['r2']}</td>
    </tr>
    <tr>
      <td>Кубічна сплайн-інтерполяція</td>
      <td>scipy.interpolate.CubicSpline</td>
      <td>min={summary['interpolation']['spline_min']}, max={summary['interpolation']['spline_max']}</td>
    </tr>
    <tr>
      <td>Чисельне інтегрування</td>
      <td>scipy.integrate.quad / simpson</td>
      <td>Інтервал {integ['interval']}: quad={integ['quad_value']} (±{integ['quad_abs_error']}), simpson={integ['simpson_discrete_value']}</td>
    </tr>
    <tr>
      <td>1D-оптимізація моделі</td>
      <td>scipy.optimize.minimize_scalar</td>
      <td>min={opt1['f_min']} при x={opt1['x_min']}; max={opt1['f_max']} при x={opt1['x_max']}</td>
    </tr>
    <tr>
      <td>2D-оптимізація Розенброка</td>
      <td>scipy.optimize.minimize ({opt2['method']})</td>
      <td>Оптимум={opt2['opt_point']}, f*={opt2['f_opt']}, ітерацій={opt2['iterations']}</td>
    </tr>
    <tr>
      <td>Система нелінійних рівнянь</td>
      <td>scipy.optimize.root (hybr)</td>
      <td>Розв'язок={sys_res['solution']}, норма нев'язки={sys_res['residual_norm']}</td>
    </tr>
  </table>
  <h2>2. Графічні матеріали</h2>
  {img_tags}
</body>
</html>
"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        return path