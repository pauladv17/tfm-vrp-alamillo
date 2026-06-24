"""
Funciones de navegación, cálculo de rutas y simulación de movimiento.
Requiere llamar a setup() antes de usar cualquier función.
"""
import numpy as np
from collections import deque
from functools import lru_cache

# Variables de módulo — se inicializan con setup()
base_matrix          = None
nodos                = None
basura               = None
puntos_all           = None
puntos_trash         = None
nodos_iniciales_global = None
separadores          = None
matriz_inicio_trash  = None
matriz_trash_global  = None


def setup(base_matrix_, nodos_, basura_, puntos_all_, puntos_trash_,
          nodos_iniciales_global_, separadores_, matriz_inicio_trash_, matriz_trash_):
    """Inicializa las variables de módulo necesarias para todas las funciones."""
    global base_matrix, nodos, basura, puntos_all, puntos_trash
    global nodos_iniciales_global, separadores, matriz_inicio_trash, matriz_trash_global

    base_matrix            = base_matrix_
    nodos                  = nodos_
    basura                 = basura_
    puntos_all             = puntos_all_
    puntos_trash           = puntos_trash_
    nodos_iniciales_global = nodos_iniciales_global_
    separadores            = separadores_
    matriz_inicio_trash    = matriz_inicio_trash_
    matriz_trash_global    = matriz_trash_
    camino_bfs_cached.cache_clear()


# ── Utilidades de ruta ────────────────────────────────────────────────────────

def dividir_rutas(individual, sep=None):
    """Separa el cromosoma en sub-rutas usando los separadores."""
    if sep is None:
        sep = separadores
    ruta, rutas = [], []
    for gen in individual:
        if gen in sep:
            rutas.append(ruta)
            ruta = []
        else:
            ruta.append(gen)
    rutas.append(ruta)
    return rutas


def calcular_distancias(rutas, matriz_bt=None, matriz_tt=None):
    """Calcula la distancia total recorrida por cada vehículo según las matrices BFS."""
    if matriz_bt is None:
        matriz_bt = matriz_inicio_trash
    if matriz_tt is None:
        matriz_tt = matriz_trash_global

    distancias = []
    for k, r in enumerate(rutas):
        if len(r) == 0:
            distancias.append(0)
            continue
        d  = matriz_bt[k, r[0]]
        d += sum(matriz_tt[a, b] for a, b in zip(r[:-1], r[1:]))
        d += matriz_bt[k, r[-1]]
        distancias.append(d)
    return distancias


def cargas_por_ruta(rutas):
    """Devuelve la suma de carga de basura asignada a cada vehículo."""
    return [sum(float(puntos_trash[p][3]) for p in ruta) for ruta in rutas]


# ── BFS ───────────────────────────────────────────────────────────────────────

def camino_bfs(origen, destino, mapa):
    """Devuelve la lista de celdas del camino más corto (BFS) entre origen y destino."""
    moves = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    rows, cols = mapa.shape
    r0, c0 = map(int, origen)
    rd, cd = map(int, destino)

    visited = np.zeros((rows, cols), dtype=bool)
    parent  = {}
    q = deque([(r0, c0)])
    visited[r0, c0] = True

    while q:
        r, c = q.popleft()
        if (r, c) == (rd, cd):
            break
        for dr, dc in moves:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc] and mapa[nr, nc] == 1:
                visited[nr, nc] = True
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))

    if (rd, cd) != (r0, c0) and (rd, cd) not in parent:
        return []

    camino, actual = [], (rd, cd)
    while actual != (r0, c0):
        camino.append(actual)
        actual = parent[actual]
    camino.append((r0, c0))
    camino.reverse()
    return camino


@lru_cache(maxsize=None)
def camino_bfs_cached(origen, destino):
    """Versión cacheada de camino_bfs (usa base_matrix del módulo)."""
    return tuple(camino_bfs(origen, destino, base_matrix))


# ── Simulación con evitación de colisiones ────────────────────────────────────

def construir_timeline(ind):
    """
    Simula el movimiento paso a paso (tick a tick) de todos los vehículos.

    Evitación de colisiones: si dos barcos van a ocupar la misma celda
    (o cruzarse), el que más ruta le queda espera un tick.
    """
    from collections import deque as _deque

    rutas = dividir_rutas(ind)
    n_v   = len(rutas)

    trash_left = {
        (int(nodos[k][0]), int(nodos[k][1]))
        for k in range(len(nodos)) if basura[k, 0] > 0
    }

    inicio_c = [
        (int(puntos_all[nodos_iniciales_global[i]][1]),
         int(puntos_all[nodos_iniciales_global[i]][2]))
        for i in range(n_v)
    ]

    objetivos = [
        _deque(
            [(int(puntos_trash[p][1]), int(puntos_trash[p][2])) for p in rutas[i]]
            + [inicio_c[i]]
        )
        for i in range(n_v)
    ]

    pos      = list(inicio_c)
    pasos    = [[] for _ in range(n_v)]
    timeline = [[ic] for ic in inicio_c]
    activo   = [True] * n_v

    def _ruta_restante(i):
        return len(pasos[i]) + len(objetivos[i]) * 30

    def _siguiente(i):
        while objetivos[i]:
            dest       = objetivos[i][0]
            es_regreso = (len(objetivos[i]) == 1)
            if es_regreso or dest in trash_left:
                camino = list(camino_bfs_cached(pos[i], dest))
                if not camino:
                    activo[i] = False
                    return
                pasos[i] = camino[1:]
                return
            objetivos[i].popleft()
        activo[i] = False

    for i in range(n_v):
        _siguiente(i)

    # Contador de ticks consecutivos en cruce por par (i,j)
    cruce_streak = {}

    def _bfs_evitando(origen, destino, celda_bloqueada):
        """BFS igual que camino_bfs pero tratando celda_bloqueada como obstáculo."""
        moves = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
        rows, cols = base_matrix.shape
        r0, c0 = int(origen[0]), int(origen[1])
        rd, cd = int(destino[0]), int(destino[1])
        rb, cb = int(celda_bloqueada[0]), int(celda_bloqueada[1])

        visited = np.zeros((rows, cols), dtype=bool)
        parent  = {}
        visited[r0, c0] = True
        q = deque([(r0, c0)])
        while q:
            r, c = q.popleft()
            if (r, c) == (rd, cd):
                break
            for dr, dc in moves:
                nr, nc = r + dr, c + dc
                if (0 <= nr < rows and 0 <= nc < cols
                        and not visited[nr, nc]
                        and base_matrix[nr, nc] == 1
                        and not (nr == rb and nc == cb)):
                    visited[nr, nc] = True
                    parent[(nr, nc)] = (r, c)
                    q.append((nr, nc))

        if (rd, cd) not in parent and (rd, cd) != (r0, c0):
            return []
        camino, actual = [], (rd, cd)
        while actual != (r0, c0):
            camino.append(actual)
            actual = parent[actual]
        camino.append((r0, c0))
        camino.reverse()
        return camino

    for _ in range(500_000):
        if not any(activo):
            break

        next_pos = [
            pasos[i][0] if (activo[i] and pasos[i]) else pos[i]
            for i in range(n_v)
        ]

        wait = [False] * n_v
        for i in range(n_v):
            for j in range(i + 1, n_v):
                if not activo[i] or not activo[j]:
                    cruce_streak.pop((i, j), None)
                    continue

                i_mueve = bool(pasos[i])
                j_mueve = bool(pasos[j])
                if not i_mueve and not j_mueve:
                    continue

                if i_mueve and j_mueve:
                    es_directo = (next_pos[i] == next_pos[j])
                    es_cruce   = (next_pos[i] == pos[j] and next_pos[j] == pos[i])

                    if es_directo:
                        cruce_streak.pop((i, j), None)
                        ri, rj = _ruta_restante(i), _ruta_restante(j)
                        wait[i if ri >= rj else j] = True

                    elif es_cruce:
                        streak = cruce_streak.get((i, j), 0) + 1
                        cruce_streak[(i, j)] = streak

                        if streak <= 2:
                            # Ambos esperan
                            wait[i] = True
                            wait[j] = True
                        else:
                            # Tras 2 ticks bloqueados: j (menor prioridad) busca
                            # una ruta alternativa que evite la celda de i.
                            cruce_streak[(i, j)] = 0
                            if objetivos[j]:
                                dest_j   = objetivos[j][0]
                                alt      = _bfs_evitando(pos[j], dest_j, pos[i])
                                if alt:
                                    pasos[j] = alt[1:]   # nueva ruta sin conflicto
                                else:
                                    # Sin alternativa: j espera un tick más
                                    wait[j] = True
                            wait[i] = False  # i puede avanzar
                    else:
                        cruce_streak.pop((i, j), None)

                elif i_mueve:
                    if next_pos[i] == pos[j]:
                        wait[i] = True
                else:
                    if next_pos[j] == pos[i]:
                        wait[j] = True

        for i in range(n_v):
            if not activo[i]:
                timeline[i].append(pos[i])
                continue
            if not wait[i] and pasos[i]:
                pos[i] = pasos[i].pop(0)
            timeline[i].append(pos[i])

        for i in range(n_v):
            if activo[i]:
                trash_left.discard(pos[i])

        for i in range(n_v):
            if activo[i] and not pasos[i] and not wait[i]:
                if objetivos[i]:
                    objetivos[i].popleft()
                _siguiente(i)

    return timeline


def hay_colision(timelines):
    """Verificador de colisiones — con construir_timeline no debería ocurrir."""
    max_t = max(len(t) for t in timelines)
    ext   = [t + [t[-1]] * (max_t - len(t)) for t in timelines]
    n     = len(ext)

    for t in range(max_t):
        posiciones = [ext[i][t] for i in range(n)]
        if len(posiciones) != len(set(posiciones)):
            return True
        if t < max_t - 1:
            for i in range(n):
                for j in range(i + 1, n):
                    if ext[i][t] == ext[j][t+1] and ext[j][t] == ext[i][t+1]:
                        return True
    return False


# ── 2-opt: mejora local de rutas ─────────────────────────────────────────────

def _coste_ruta(ruta, k, mbt, mtt):
    """Distancia total de la sub-ruta del vehículo k (ida + vuelta al depósito)."""
    if not ruta:
        return 0
    d  = mbt[k, ruta[0]]
    d += sum(mtt[ruta[a], ruta[a+1]] for a in range(len(ruta)-1))
    d += mbt[k, ruta[-1]]
    return d


def _2opt_ruta(ruta, k, mbt, mtt, max_iter=10):
    """
    Aplica 2-opt a la sub-ruta de un vehículo (first-improvement, máx max_iter pasadas).
    Devuelve la ruta mejorada.

    Reversa el segmento ruta[i+1:j+1]. Los arcos que cambian son:
      - ELIMINA: (ruta[i] → ruta[i+1])  y  (ruta[j] → ruta[j+1] o depósito)
      - AÑADE:   (ruta[i] → ruta[j])    y  (ruta[i+1] → ruta[j+1] o depósito)
    """
    mejor = list(ruta)
    n     = len(mejor)
    for _ in range(max_iter):
        mejorado = False
        for i in range(n - 1):
            for j in range(i + 2, n):
                # Arcos eliminados
                d_elim_1 = mtt[mejor[i], mejor[i+1]]
                d_elim_2 = mbt[k, mejor[j]] if j == n-1 else mtt[mejor[j], mejor[j+1]]
                # Arcos añadidos
                d_add_1  = mtt[mejor[i], mejor[j]]
                d_add_2  = mbt[k, mejor[i+1]] if j == n-1 else mtt[mejor[i+1], mejor[j+1]]

                if (d_add_1 + d_add_2) - (d_elim_1 + d_elim_2) < -1e-9:
                    mejor[i+1:j+1] = mejor[i+1:j+1][::-1]
                    mejorado = True
                    break
            if mejorado:
                break
        if not mejorado:
            break
    return mejor


def mejorar_2opt(individual):
    """
    Aplica 2-opt a cada sub-ruta del individuo.
    Devuelve un nuevo individuo (misma clase) con las rutas mejoradas.
    """
    from copy import deepcopy

    mbt = matriz_inicio_trash
    mtt = matriz_trash_global
    ind_nuevo = deepcopy(individual)

    rutas = dividir_rutas(ind_nuevo)
    rutas_mejoradas = [_2opt_ruta(r, k, mbt, mtt) for k, r in enumerate(rutas)]

    # Reconstruir el cromosoma con separadores
    genes = []
    for k, r in enumerate(rutas_mejoradas):
        genes.extend(r)
        if k < len(rutas_mejoradas) - 1:
            genes.append(separadores[k])

    ind_nuevo[:] = genes
    return ind_nuevo


# ── Matriz de distancias ──────────────────────────────────────────────────────

def matriz_distancia(puntos_array, mapa):
    """Calcula la matriz de distancias mínimas (BFS) entre todos los puntos dados."""
    coords = puntos_array[:, 1:3].astype(int)
    n      = len(coords)

    distance_matrix  = np.full((n, n), -1, dtype=int)
    np.fill_diagonal(distance_matrix, 0)
    coord_to_index   = {tuple(coords[i]): i for i in range(n)}
    moves            = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    rows, cols       = mapa.shape

    for i in range(n):
        r0, c0  = coords[i]
        visited = np.zeros((rows, cols), dtype=bool)
        dist    = np.full((rows, cols), -1, dtype=int)
        q       = deque([(r0, c0)])
        visited[r0, c0] = True
        dist[r0, c0]    = 0

        while q:
            r, c = q.popleft()
            if (r, c) in coord_to_index:
                j = coord_to_index[(r, c)]
                distance_matrix[i, j] = dist[r, c]
                distance_matrix[j, i] = dist[r, c]
            for dr, dc in moves:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc] and mapa[nr, nc] == 1:
                    visited[nr, nc] = True
                    dist[nr, nc]    = dist[r, c] + 1
                    q.append((nr, nc))

    return distance_matrix
