import numpy as np
import matplotlib.pyplot as plt

from functions import rastrigin


def plot_function(best_position):
    x = np.linspace(-5.12, 5.12, 150)
    y = np.linspace(-5.12, 5.12, 150)

    X, Y = np.meshgrid(x, y)

    Z = 20 + X ** 2 + Y ** 2 - 10 * (
        np.cos(2 * np.pi * X) + np.cos(2 * np.pi * Y)
    )

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.8)

    ax.scatter(
        best_position[0],
        best_position[1],
        rastrigin(best_position),
        color="red",
        s=100,
        label="Найденный минимум"
    )

    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("f(x)")
    ax.set_title("Функция Растригина")
    ax.legend()

    plt.savefig("function.png", dpi=300)
    plt.show()


def plot_convergence(history):
    plt.figure(figsize=(10, 5))

    plt.plot(range(1, len(history) + 1), history)
    plt.xlabel("Итерация")
    plt.ylabel("Лучшее значение функции")
    plt.title("Сходимость алгоритма PSO")
    plt.grid()

    plt.savefig("convergence.png", dpi=300)
    plt.show()