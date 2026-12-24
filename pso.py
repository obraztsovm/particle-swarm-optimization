import numpy as np


def pso(function, n=2, particles=30, iterations=100,
        lower=-5.12, upper=5.12, c1=2.0, c2=2.0, w=0.7,
        mutation_probability=0.0, patience=None, tolerance=1e-10):

    positions = np.random.uniform(lower, upper, (particles, n))
    velocities = np.zeros((particles, n))

    personal_best = positions.copy()
    personal_values = np.array([function(x) for x in positions])

    best_index = np.argmin(personal_values)
    global_best = personal_best[best_index].copy()
    global_value = personal_values[best_index]

    history = []
    position_history = [positions.copy()]
    best_history = [global_best.copy()]

    stagnation = 0
    reference_value = global_value

    for iteration in range(iterations):
        for i in range(particles):
            r1 = np.random.rand(n)
            r2 = np.random.rand(n)

            velocities[i] = (
                w * velocities[i]
                + c1 * r1 * (personal_best[i] - positions[i])
                + c2 * r2 * (global_best - positions[i])
            )

            positions[i] += velocities[i]
            positions[i] = np.clip(positions[i], lower, upper)

            if mutation_probability > 0:
                if np.random.rand() < mutation_probability:
                    coordinate = np.random.randint(n)
                    positions[i][coordinate] = np.random.uniform(
                        lower, upper
                    )
                    velocities[i][coordinate] = 0

            value = function(positions[i])

            if value < personal_values[i]:
                personal_best[i] = positions[i].copy()
                personal_values[i] = value

            if value < global_value:
                global_best = positions[i].copy()
                global_value = value

        history.append(global_value)
        position_history.append(positions.copy())
        best_history.append(global_best.copy())

        if reference_value - global_value > tolerance:
            stagnation = 0
            reference_value = global_value
        else:
            stagnation += 1

        if patience is not None and stagnation >= patience:
            break

    return (
        global_best,
        global_value,
        history,
        position_history,
        best_history
    )