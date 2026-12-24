import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.widgets import Slider


def show_swarm(position_history, best_history):
    x = np.linspace(-5.12, 5.12, 300)
    y = np.linspace(-5.12, 5.12, 300)

    X, Y = np.meshgrid(x, y)

    Z = 20 + X ** 2 + Y ** 2 - 10 * (
        np.cos(2 * np.pi * X) + np.cos(2 * np.pi * Y)
    )

    fig, ax = plt.subplots(figsize=(9, 8))
    plt.subplots_adjust(bottom=0.15)

    contour = ax.contourf(X, Y, Z, levels=40, cmap="viridis")
    fig.colorbar(contour, ax=ax, label="f(x)")

    points = ax.scatter(
        position_history[0][:, 0],
        position_history[0][:, 1],
        color="white",
        edgecolors="black",
        label="Частицы"
    )

    best_point = ax.scatter(
        best_history[0][0],
        best_history[0][1],
        color="red",
        marker="*",
        s=200,
        label="Лучшее решение"
    )

    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("Итерация 0")
    ax.legend(loc="upper right")

    slider_ax = fig.add_axes([0.2, 0.05, 0.6, 0.03])

    slider = Slider(
        slider_ax,
        "Итерация",
        0,
        len(position_history) - 1,
        valinit=0,
        valstep=1
    )

    def update(value):
        iteration = int(value)

        points.set_offsets(position_history[iteration])
        best_point.set_offsets([best_history[iteration]])

        ax.set_title(f"Итерация {iteration}")
        fig.canvas.draw_idle()

    slider.on_changed(update)

    Path("results").mkdir(exist_ok=True)

    last = len(position_history) - 1

    for iteration in [0, 10, 50, last]:
        slider.set_val(iteration)

        fig.savefig(
            f"results/swarm_{iteration}.png",
            dpi=300
        )

    slider.set_val(0)

    plt.show()

