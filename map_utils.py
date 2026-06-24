import numpy as np
from scipy.signal import convolve2d


def get_frontier(base_matrix):
    """Devuelve los nodos del mapa que tienen al menos un vecino fuera del agua."""
    kernel = np.ones((3, 3), dtype=int)
    neighbors = convolve2d(base_matrix, kernel, mode='same')
    frontier = (base_matrix == 1) & (neighbors < 9)
    return np.argwhere(frontier)


def snap_to_closest(point, candidates):
    """Proyecta un punto al candidato navegable más cercano (distancia euclidiana)."""
    if len(candidates) == 0:
        return point
    dists = np.sum((candidates - np.array(point)) ** 2, axis=1)
    return tuple(candidates[np.argmin(dists)])


def escalar_y_suavizar(base_matrix_original, factor=4, smooth_threshold=3):
    """Escala el mapa binario por `factor` y suaviza el contorno."""
    nodos_original = np.argwhere(base_matrix_original == 1)
    rows, cols = base_matrix_original.shape

    base_matrix = np.zeros((rows * factor, cols * factor), dtype=int)
    for r, c in nodos_original:
        base_matrix[r * factor:(r + 1) * factor, c * factor:(c + 1) * factor] = 1

    kernel = np.ones((3, 3), dtype=int)
    kernel[1, 1] = 0
    vecinos_agua = convolve2d(base_matrix, kernel, mode='same', boundary='fill', fillvalue=0)
    celdas_nuevas = (base_matrix == 0) & (vecinos_agua >= smooth_threshold)
    base_matrix[celdas_nuevas] = 1

    return base_matrix


def escalar_posiciones(initial_positions, factor=4):
    """Escala y centra las posiciones iniciales al mapa ampliado."""
    return [
        (int(p[0] * factor + factor // 2), int(p[1] * factor + factor // 2))
        for p in initial_positions
    ]
