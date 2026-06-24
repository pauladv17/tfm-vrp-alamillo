"""
Configuración de DEAP y bucles principales del algoritmo genético.
"""
import random
import contextlib
import numpy
from deap import algorithms, base, creator, tools

from vrp.fitness import evalVRP_dist, evalVRP_load, evalVRP_combined, evalVRP_pareto
from vrp import routing


# Registrar tipos DEAP (solo la primera vez)
with contextlib.suppress(Exception):
    creator.create("FitnessMin",   base.Fitness, weights=(-1.0,))
    creator.create("Individual",   list,         fitness=creator.FitnessMin)

with contextlib.suppress(Exception):
    creator.create("FitnessMulti", base.Fitness, weights=(-1.0, -1.0))
    creator.create("IndividualMulti", list,      fitness=creator.FitnessMulti)


def crear_toolbox(fitness_fn, ind_size):
    """Crea y devuelve un toolbox DEAP mono-objetivo con los operadores estándar."""
    tb = base.Toolbox()
    tb.register("indices",    random.sample, range(ind_size), ind_size)
    tb.register("individual", tools.initIterate, creator.Individual, tb.indices)
    tb.register("population", tools.initRepeat,  list, tb.individual)
    tb.register("mate",       tools.cxOrdered)
    tb.register("mutate",     tools.mutShuffleIndexes, indpb=0.15)
    tb.register("select",     tools.selTournament, tournsize=4)
    tb.register("evaluate",   fitness_fn)
    return tb


def crear_toolbox_pareto(ind_size):
    """Crea y devuelve un toolbox DEAP bi-objetivo (NSGA-II)."""
    tb = base.Toolbox()
    tb.register("indices",    random.sample, range(ind_size), ind_size)
    tb.register("individual", tools.initIterate, creator.IndividualMulti, tb.indices)
    tb.register("population", tools.initRepeat,  list, tb.individual)
    tb.register("mate",       tools.cxOrdered)
    tb.register("mutate",     tools.mutShuffleIndexes, indpb=0.15)
    tb.register("select",     tools.selNSGA2)
    tb.register("evaluate",   evalVRP_pareto)
    return tb


def main(toolbox, n_pop=200, n_gen=400, cxpb=0.7, mutpb=0.3, paciencia=50, seed=42):
    """
    Bucle principal del AG mono-objetivo con reinicio parcial.
    Devuelve (hof, logbook).
    """
    random.seed(seed)
    pop        = toolbox.population(n=n_pop)
    hof        = tools.HallOfFame(1)
    stats      = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", numpy.mean)
    stats.register("std", numpy.std)
    stats.register("min", numpy.min)
    stats.register("max", numpy.max)

    logbook       = tools.Logbook()
    sin_mejora    = 0
    mejor_fitness = float('inf')

    for gen in range(n_gen):
        pop, log = algorithms.eaMuPlusLambda(
            pop, toolbox, n_pop, n_pop, cxpb, mutpb, 1,
            stats=stats, halloffame=hof, verbose=False,
        )
        logbook      += log[-1:]
        fitness_actual = hof[0].fitness.values[0]

        if fitness_actual < mejor_fitness:
            mejor_fitness = fitness_actual
            sin_mejora    = 0
        else:
            sin_mejora += 1

        if sin_mejora >= paciencia:
            n_nuevos           = n_pop // 2
            pop[n_nuevos:]     = toolbox.population(n=n_nuevos)
            sin_mejora         = 0
            print(f"  Gen {gen}: reinicio parcial (fitness={mejor_fitness:.1f})")

    return hof, logbook


def main_pareto(toolbox_p, n_pop=200, n_gen=500, cxpb=0.7, mutpb=0.3):
    """
    Bucle NSGA-II bi-objetivo.
    Devuelve (pop, hof, logbook).
    """
    random.seed(42)
    pop   = toolbox_p.population(n=n_pop)
    hof   = tools.ParetoFront()
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("min", numpy.min, axis=0)

    pop, log = algorithms.eaMuPlusLambda(
        pop, toolbox_p, n_pop, n_pop, cxpb, mutpb, n_gen,
        stats=stats, halloffame=hof, verbose=False,
    )
    return pop, hof, log


def main_pareto_pesos(pesos, n_pop=200, n_gen=400, cxpb=0.7, mutpb=0.3, paciencia=50):
    """
    Aproxima el frente de Pareto mediante suma ponderada.
    Para cada (peso_dist, peso_carga) en `pesos` ejecuta el GA mono-objetivo
    con evalVRP_combined y registra los objetivos reales (dist, desequilibrio).
    Devuelve la lista de soluciones no dominadas como dicts:
      {'individual', 'peso_dist', 'dist', 'desequilibrio'}.
    """
    from vrp.fitness import evalVRP_combined, evalVRP_pareto
    from vrp import routing as _routing

    n_pts    = len(_routing.puntos_trash)
    ind_size = n_pts + len(_routing.separadores)
    soluciones = []

    for i, (pd, pc) in enumerate(pesos):
        def fitness_fn(ind, _pd=pd, _pc=pc):
            return evalVRP_combined(ind, peso_dist=_pd, peso_carga=_pc)

        tb = crear_toolbox(fitness_fn, ind_size)
        hof, log = main(tb, n_pop=n_pop, n_gen=n_gen, cxpb=cxpb, mutpb=mutpb,
                        paciencia=paciencia, seed=42)
        dist, deseq = evalVRP_pareto(hof[0])
        soluciones.append({
            "individual":    hof[0],
            "peso_dist":     pd,
            "dist":          dist,
            "desequilibrio": deseq,
            "log":           log,
        })
        print(f"  peso_dist={pd:.1f} → dist={dist:.1f}, deseq={deseq:.1f}")

    no_dom = []
    for s in soluciones:
        dominada = any(
            o["dist"] <= s["dist"] and o["desequilibrio"] <= s["desequilibrio"]
            and (o["dist"] < s["dist"] or o["desequilibrio"] < s["desequilibrio"])
            for o in soluciones if o is not s
        )
        if not dominada:
            no_dom.append(s)
    return no_dom, soluciones
