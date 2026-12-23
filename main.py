"""Головний модуль програми: інтерактивне меню, налаштування параметрів та оркестрація обчислень."""

import sys
import pandas as pd
from data_manager import DataManager
from solver import NumericalSolver
from visualizer import ResultVisualizer


def read_float(prompt: str, default: float) -> float:
    """Безпечне зчитування дійсного числа з клавіатури зі значенням за замовчуванням."""
    raw = input(f"{prompt} [за замовчуванням {default}]: ").strip()
    if not raw:
        return default
    try:
        return float(raw.replace(",", "."))
    except ValueError as exc:
        raise ValueError(f"Некоректне числове значення: '{raw}'.") from exc


def run_full_analysis(
    csv_path: str = "experiment_data.csv",
    int_bounds: tuple = (0.0, 10.0),
    opt1d_bounds: tuple = (0.0, 10.0),
    opt2d_method: str = "BFGS",
    output_dir: str = "output",
) -> dict:
    """Виконує повний цикл аналізу, візуалізації та збереження результатів у CSV, JSON і HTML."""
    dm = DataManager(output_dir=output_dir)
    if csv_path == "experiment_data.csv":
        dm.generate_sample_csv(csv_path)

    print(f"[1/6] Завантаження та очищення даних із '{csv_path}'...")
    df = dm.load_csv(csv_path)
    x_data = df["x"].to_numpy()
    y_data = df["y"].to_numpy()
    print(f"      Завантажено коректних точок: {len(df)} (діапазон x: [{x_data.min():.2f}, {x_data.max():.2f}])")

    solver = NumericalSolver(x_data, y_data)
    viz = ResultVisualizer(output_dir=output_dir)

    print("[2/6] Виконання нелінійної апроксимації (curve_fit) та сплайн-інтерполяції (CubicSpline)...")
    fit_res = solver.fit_curve()
    spline_res = solver.build_spline()

    print("[3/6] Виконання чисельного інтегрування (quad, simpson)...")
    int_res = solver.integrate_model(int_bounds[0], int_bounds[1])

    print("[4/6] Виконання 1D- та 2D-оптимізації і розв'язання системи нелінійних рівнянь...")
    opt1d_res = solver.optimize_1d_model(opt1d_bounds)
    opt2d_res = solver.optimize_2d_rosenbrock(method=opt2d_method)
    sys_res = solver.solve_nonlinear_system()

    print("[5/6] Побудова та збереження графіків у PNG...")
    p = fit_res["params"]
    y_fit_dense = solver.damping_model(spline_res["x_dense"], p["a"], p["b"], p["omega"], p["c"])

    c1 = viz.plot_approximation_and_interpolation(
        x_data, y_data, spline_res["x_dense"], spline_res["y_spline"], y_fit_dense, fit_res["residuals"]
    )
    c2 = viz.plot_integration_and_extrema(spline_res["x_dense"], y_fit_dense, int_res, opt1d_res)
    c3 = viz.plot_2d_optimization_and_system(opt2d_res, sys_res, solver.rosenbrock_2d)

    summary = {
        "curve_fit": {
            "params": fit_res["params"],
            "rmse": fit_res["rmse"],
            "r2": fit_res["r2"],
        },
        "interpolation": {
            "spline_min": spline_res["spline_min"],
            "spline_max": spline_res["spline_max"],
        },
        "integration": int_res,
        "optimization_1d": opt1d_res,
        "optimization_2d": {k: v for k, v in opt2d_res.items() if k != "trajectory"},
        "nonlinear_system": sys_res,
    }

    print("[6/6] Експорт результатів у CSV, JSON та формування HTML-звіту...")
    processed_df = pd.DataFrame({
        "x": x_data,
        "y_observed": y_data,
        "y_fitted": fit_res["y_pred"].round(5),
        "residual": fit_res["residuals"].round(5),
    })
    csv_out = dm.export_table_csv(processed_df, "processed_data.csv")
    json_out = dm.export_results_json(summary, "results.json")
    html_out = viz.generate_html_report(summary, [c1, c2, c3], "summary_report.html")

    print("\n" + "=" * 68)
    print("ПІДСУМКОВІ РЕЗУЛЬТАТИ ЧИСЕЛЬНОГО АНАЛІЗУ (SciPy, Варіант 13)")
    print("=" * 68)
    print(f"1. Апроксимація (curve_fit): a={p['a']}, b={p['b']}, omega={p['omega']}, c={p['c']}")
    print(f"   Точність моделі: RMSE = {fit_res['rmse']}, R^2 = {fit_res['r2']}")
    print(f"2. Сплайн-інтерполяція: min = {spline_res['spline_min']}, max = {spline_res['spline_max']}")
    print(f"3. Інтегрування на {int_res['interval']}: quad = {int_res['quad_value']} (похибка {int_res['quad_abs_error']})")
    print(f"   Метод Сімпсона (дискретний): {int_res['simpson_discrete_value']}")
    print(f"4. Екстремуми моделі на {opt1d_res['bounds']}:")
    print(f"   min f({opt1d_res['x_min']}) = {opt1d_res['f_min']} | max f({opt1d_res['x_max']}) = {opt1d_res['f_max']}")
    print(f"5. 2D-оптимізація Розенброка ({opt2d_res['method']}): x* = {opt2d_res['opt_point']}, "
          f"f* = {opt2d_res['f_opt']}, ітерацій = {opt2d_res['iterations']}")
    print(f"6. Система нелінійних рівнянь (root): x* = {sys_res['solution']}, норма нев'язки = {sys_res['residual_norm']}")
    print("-" * 68)
    print(f"Збережені файли:\n  CSV : {csv_out}\n  JSON: {json_out}\n  HTML: {html_out}")
    print(f"  PNG : {c1}, {c2}, {c3}")
    print("=" * 68)
    return summary


def interactive_menu():
    """Інтерактивне консольне меню для гнучкого налаштування параметрів без зміни коду."""
    csv_path = "experiment_data.csv"
    int_bounds = (0.0, 10.0)
    opt1d_bounds = (0.0, 10.0)
    opt2d_method = "BFGS"

    while True:
        print("\nМЕНЮ ПРОГРАМИ (SciPy — Варіант 13)")
        print(f"1. Запустити повний аналіз (файл: {csv_path}, метод 2D: {opt2d_method})")
        print(f"2. Змінити межі інтегрування (поточні: {int_bounds})")
        print(f"3. Змінити метод 2D-оптимізації (поточний: {opt2d_method})")
        print(f"4. Вказати інший CSV-файл (поточний: {csv_path})")
        print("0. Вихід")

        choice = input("Оберіть пункт меню: ").strip()
        try:
            if choice == "1":
                run_full_analysis(csv_path, int_bounds, opt1d_bounds, opt2d_method)
            elif choice == "2":
                a = read_float("Введіть нижню межу інтегрування a", int_bounds[0])
                b = read_float("Введіть верхню межу інтегрування b", int_bounds[1])
                if a >= b:
                    raise ValueError("Нижня межа повинна бути меншою за верхню.")
                int_bounds = (a, b)
                print(f"Нові межі інтегрування встановлено: {int_bounds}")
            elif choice == "3":
                method = input("Введіть метод (BFGS / Nelder-Mead / Powell / L-BFGS-B): ").strip()
                if method not in {"BFGS", "Nelder-Mead", "Powell", "L-BFGS-B"}:
                    raise ValueError(f"Невідомий метод оптимізації: '{method}'.")
                opt2d_method = method
                print(f"Обрано метод оптимізації: {opt2d_method}")
            elif choice == "4":
                new_path = input("Введіть шлях до CSV-файлу: ").strip()
                if not new_path:
                    raise ValueError("Шлях до файлу не може бути порожнім.")
                csv_path = new_path
                print(f"Встановлено шлях до файлу: {csv_path}")
            elif choice == "0":
                print("Роботу програми завершено.")
                break
            else:
                print("Помилка: оберіть коректний пункт меню (0–4).")
        except (FileNotFoundError, KeyError, ValueError, RuntimeError) as err:
            print(f"[ПОМИЛКА]: {err}")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        run_full_analysis()
    else:
        interactive_menu()