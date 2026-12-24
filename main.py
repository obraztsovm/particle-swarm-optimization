import numpy as np

from functions import rastrigin
from pso import pso
from visualization import plot_function, plot_convergence
from swarm_viewer import show_swarm


def main():
    np.random.seed(42)

    position, value, history, positions, bests = pso(
        rastrigin,
        n=2,
        particles=50,
        iterations=200
    )

    print("Найденная точка:", position)
    print("Значение функции:", value)
    print("Количество итераций:", len(history))

    plot_function(position)
    plot_convergence(history)
    show_swarm(positions, bests)


if __name__ == "__main__":
    main()