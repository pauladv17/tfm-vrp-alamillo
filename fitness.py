"""
Funciones de evaluación (fitness) para el algoritmo genético.
Importa las utilidades de routing; requiere que routing.setup() haya sido llamado.
"""
from vrp.routing import dividir_rutas, calcular_distancias, cargas_por_ruta
from vrp import routing


def evalVRP_dist(individual):
    """
    Minimiza la distancia máxima y la suma de las distancias de todas las rutas.
    """
    rutas = dividir_rutas(individual)
    if any(len(r) == 0 for r in rutas):
        return (float(999999),)
    distancias   = calcular_distancias(rutas)
    dist_max     = max(distancias)
    dist_suma    = sum(distancias)
    fitness_dist = 0.9 * dist_max + 0.1 * dist_suma

    return (fitness_dist,)


def evalVRP_load(individual):
    """Minimiza el desequilibrio de carga (max - min) entre vehículos."""
    rutas = dividir_rutas(individual)
    if any(len(r) == 0 for r in rutas):
        return (float(999999),)
    cargas = cargas_por_ruta(rutas)
    fitness_load = max(cargas) - min(cargas)
    return (fitness_load,)


def evalVRP_combined(individual, peso_dist=0.6, peso_carga=0.4):
    """Minimiza una combinación ponderada de distancia y desequilibrio de carga."""
    rutas = dividir_rutas(individual)
    if any(len(r) == 0 for r in rutas):
        return (float(999999),)
    distancias   = calcular_distancias(rutas)
    dist_max     = max(distancias)
    dist_suma    = sum(distancias)
    fitness_dist = 0.9 * dist_max + 0.1 * dist_suma
    cargas       = [sum(routing.puntos_trash[p][3] for p in ruta) for ruta in rutas]
    fitness_load = max(cargas) - min(cargas)
    return (float(peso_dist * fitness_dist + peso_carga * fitness_load),)


def evalVRP_pareto(individual):
    """Fitness bi-objetivo para NSGA-II: (dist_max, desequilibrio_carga)."""
    rutas = dividir_rutas(individual)
    if any(len(r) == 0 for r in rutas):
        return (float(999999), float(999999))
    distancias    = calcular_distancias(rutas)
    cargas        = [sum(routing.puntos_trash[p][3] for p in ruta) for ruta in rutas]
    desequilibrio = max(cargas) - min(cargas)
    fitness_dist  = 0.9 * max(distancias) + 0.1 * sum(distancias)
    return (float(fitness_dist), float(desequilibrio))
