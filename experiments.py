from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from functions import rastrigin
from pso import pso


RESULTS = Path("results")
RUNS = 10


def run_experiment(name, configurations):
    rows = []
    raw_rows = []

    for label, parameters in configurations:
        values = []
        times = []
        iterations = []

        settings = {
            "n": 2,
            "particles": 50,
            "iterations": 200,
            "c1": 2.0,
            "c2": 2.0,
            "w": 0.7
        }

        settings.update(parameters)

        for seed in range(RUNS):
            np.random.seed(seed)

            start = perf_counter()

            _, value, history, _, _ = pso(
                rastrigin,
                **settings
            )

            elapsed = perf_counter() - start

            values.append(abs(value))
            times.append(elapsed)
            iterations.append(len(history))

            raw_rows.append({
                "parameter": label,
                "seed": seed,
                "error": abs(value),
                "time": elapsed,
                "iterations": len(history)
            })

        success_rate = np.mean(
            np.array(values) <= 1e-6
        ) * 100

        rows.append({
            "parameter": label,
            "mean_error": np.mean(values),
            "std_error": np.std(values),
            "mean_time": np.mean(times),
            "mean_iterations": np.mean(iterations),
            "success_rate": success_rate
        })

        print(f"Завершено: {name}, {label}")

    df = pd.DataFrame(rows)

    df.to_csv(
        RESULTS / f"{name}.csv",
        index=False
    )

    pd.DataFrame(raw_rows).to_csv(
        RESULTS / f"{name}_raw.csv",
        index=False
    )

    print(df.to_string(index=False))
    print()

    plot_results(df, name)

    return df


def plot_results(df, name):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    x = df["parameter"]

    axes[0, 0].bar(x, df["mean_error"])
    axes[0, 0].set_title("Средняя ошибка")
    axes[0, 0].set_ylabel("Ошибка")

    axes[0, 1].bar(x, df["mean_time"])
    axes[0, 1].set_title("Среднее время работы")
    axes[0, 1].set_ylabel("Секунды")

    axes[1, 0].bar(x, df["mean_iterations"])
    axes[1, 0].set_title("Среднее количество итераций")
    axes[1, 0].set_ylabel("Итерации")

    axes[1, 1].bar(x, df["success_rate"])
    axes[1, 1].set_title("Доля успешных запусков")
    axes[1, 1].set_ylabel("Проценты")
    axes[1, 1].set_ylim(0, 105)

    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelrotation=15)

    titles = {
        "particles": "Влияние количества частиц",
        "mutation": "Влияние вероятности мутации",
        "stopping": "Влияние критерия остановки",
        "dimensions": "Влияние размерности функции",
        "coefficients": "Влияние коэффициентов ускорения"
    }

    fig.suptitle(titles[name], fontsize=16)

    plt.tight_layout()
    plt.savefig(RESULTS / f"{name}.png", dpi=300)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)

    run_experiment("particles", [
        ("10", {"particles": 10}),
        ("30", {"particles": 30}),
        ("50", {"particles": 50}),
        ("100", {"particles": 100})
    ])

    run_experiment("mutation", [
        ("0", {"mutation_probability": 0.0}),
        ("0.01", {"mutation_probability": 0.01}),
        ("0.05", {"mutation_probability": 0.05}),
        ("0.1", {"mutation_probability": 0.1})
    ])

    run_experiment("stopping", [
        ("100 итераций", {"iterations": 100}),
        ("200 итераций", {"iterations": 200}),
        ("Застой 20", {"patience": 20}),
        ("Застой 50", {"patience": 50})
    ])

    run_experiment("dimensions", [
        ("2", {"n": 2}),
        ("3", {"n": 3}),
        ("5", {"n": 5}),
        ("10", {"n": 10})
    ])

    run_experiment("coefficients", [
        ("1.5 / 2.5", {"c1": 1.5, "c2": 2.5}),
        ("2.0 / 2.0", {"c1": 2.0, "c2": 2.0}),
        ("2.5 / 1.5", {"c1": 2.5, "c2": 1.5})
    ])

    print("Все эксперименты завершены!")


if __name__ == "__main__":
    main()