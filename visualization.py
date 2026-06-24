"""
Funciones de visualización: gráficas de rutas, evolución del GA, frente de Pareto
y generación de animación HTML interactiva.
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt

from vrp.routing import (dividir_rutas, calcular_distancias, cargas_por_ruta,
                          camino_bfs, construir_timeline)
from vrp import routing


# ── Utilidades internas ───────────────────────────────────────────────────────

def _dibujar_grid(ax):
    """Dibuja el fondo del mapa (agua / tierra)."""
    bm = routing.base_matrix
    rows, cols = bm.shape
    img = np.zeros((rows, cols, 3), dtype=np.uint8)
    img[bm == 1] = [223, 243, 255]   # agua
    img[bm == 0] = [233, 216, 166]   # tierra
    ax.imshow(img, origin='upper', aspect='equal',
              extent=[-0.5, cols - 0.5, rows - 0.5, -0.5])


def _heatmap_basura(ax):
    """Superpone un heatmap de la distribución de basura."""
    bm    = routing.base_matrix
    nodos = routing.nodos
    bsra  = routing.basura
    heat  = np.zeros(bm.shape)
    for i in range(len(nodos)):
        heat[int(nodos[i][0]), int(nodos[i][1])] = bsra[i, 0]
    heat_m = np.ma.masked_where(heat == 0, heat)
    im = ax.imshow(heat_m, cmap='YlOrRd', origin='upper', aspect='equal',
                   extent=[-0.5, bm.shape[1]-0.5, bm.shape[0]-0.5, -0.5],
                   alpha=0.6, interpolation='nearest', zorder=2)
    plt.colorbar(im, ax=ax, label='Cantidad de basura', shrink=0.5, pad=0.02)


# ── Gráficas de rutas ─────────────────────────────────────────────────────────

def representa_sol(ind, factor=4):
    """Rutas en línea recta entre puntos (rápido)."""
    pt     = routing.puntos_trash
    pa     = routing.puntos_all
    nig    = routing.nodos_iniciales_global
    rutas  = dividir_rutas(ind)
    dists  = calcular_distancias(rutas)
    colores    = ["g", "b", "r", "c", "m", "y"]
    marker_s   = max(1,  int(60  / factor))
    star_s     = max(10, int(200 / factor))
    trash_s    = max(1,  int(60  / factor))
    line_w     = max(0.5, 2 / factor)

    fig, ax = plt.subplots(figsize=(14, 14))
    _dibujar_grid(ax)
    _heatmap_basura(ax)

    for i, ruta in enumerate(rutas):
        xs = [pa[nig[i]][2]] + [pt[p][2] for p in ruta] + [pa[nig[i]][2]]
        ys = [pa[nig[i]][1]] + [pt[p][1] for p in ruta] + [pa[nig[i]][1]]
        print(f"ruta v{i+1}: {[nig[i]] + ruta + [nig[i]]}  Distancia V{i+1}: {dists[i]}")
        ax.plot(xs, ys, color=colores[i], linewidth=line_w, label=f"Vehículo {i+1}")
        ax.scatter(xs, ys, color=colores[i], s=marker_s)

    for i, n in enumerate(nig):
        ax.scatter(pa[n][2], pa[n][1], marker="*", s=star_s, color="black",
                   label=f"Inicio V{i+1}")
    ax.scatter(pt[:, 2], pt[:, 1], color="orange", s=trash_s, label="Puntos basura")
    ax.invert_yaxis(); ax.grid(True, linewidth=0.3); ax.legend()
    ax.set_title("Solución VRP — rutas directas")
    return fig


def representa_bfs_sol(ind, factor=4):
    """Rutas reales navegando por el mapa (BFS)."""
    bm     = routing.base_matrix
    pt     = routing.puntos_trash
    pa     = routing.puntos_all
    nig    = routing.nodos_iniciales_global
    rutas  = dividir_rutas(ind)
    dists  = calcular_distancias(rutas)
    colores  = ["g", "b", "r", "c", "m", "y"]
    marker_s = max(1,  int(10  / factor))
    star_s   = max(10, int(220 / factor))
    trash_s  = max(1,  int(60  / factor))
    line_w   = max(0.3, 2 / factor)

    fig, ax = plt.subplots(figsize=(14, 14))
    _dibujar_grid(ax)
    _heatmap_basura(ax)

    for i, ruta in enumerate(rutas):
        inicio = (int(pa[nig[i]][1]), int(pa[nig[i]][2]))
        visita = [inicio] + [(int(pt[p][1]), int(pt[p][2])) for p in ruta] + [inicio]

        camino_total = []
        for a, b in zip(visita[:-1], visita[1:]):
            tramo = camino_bfs(a, b, bm)
            if not tramo:
                print(f"No hay camino entre {a} y {b}")
                continue
            camino_total.extend(tramo[1:] if camino_total else tramo)

        xs = [p[1] for p in camino_total]
        ys = [p[0] for p in camino_total]
        ruta_g = [int(pt[p][0]) - 1 for p in ruta]
        print(f"ruta v{i+1}: {[nig[i]] + ruta_g + [nig[i]]}  Distancia V{i+1}: {dists[i]}")
        ax.plot(xs, ys, color=colores[i], linewidth=line_w, label=f"Vehículo {i+1}")
        ax.scatter(xs, ys, color=colores[i], s=marker_s)

    for i, n in enumerate(nig):
        ax.scatter(int(pa[n][2]), int(pa[n][1]), marker="*", s=star_s,
                   color="black", label=f"Inicio V{i+1}")
    ax.scatter(pt[:, 2], pt[:, 1], color="orange", s=trash_s, label="Puntos basura")
    ax.invert_yaxis(); ax.grid(True, linewidth=0.3); ax.legend()
    ax.set_title("Solución VRP — ruta real (BFS)")
    return fig


# ── Resúmenes y métricas ──────────────────────────────────────────────────────

def resumen_cargas(ind):
    """Imprime tabla de carga y distancia por vehículo."""
    pt     = routing.puntos_trash
    rutas  = dividir_rutas(ind)
    dists  = calcular_distancias(rutas)
    cargas = [sum(pt[p][3] for p in r) for r in rutas]
    total  = sum(cargas)

    print("\n" + "="*45)
    print(f"{'Vehículo':<12} {'Puntos':>8} {'Carga':>8} {'Distancia':>12}")
    print("-"*45)
    for i, (r, c, d) in enumerate(zip(rutas, cargas, dists)):
        print(f"V{i+1:<11} {len(r):>8} {c:>8.1f} {d:>12.1f}")
    print("-"*45)
    print(f"{'TOTAL':<12} {sum(len(r) for r in rutas):>8} {total:>8.1f} {sum(dists):>12.1f}")
    print(f"\nDesequilibrio (max-min): {max(cargas)-min(cargas):.1f}")
    print(f"Desviación estándar:     {np.std(cargas):.2f}")
    print("="*45)


def plot_evolucion(log):
    """Curva de convergencia del GA (min / avg / max fitness por generación)."""
    gen      = list(range(len(log)))
    fit_mins = [e['min'] for e in log]
    fit_maxs = [min(e['max'], 10000) for e in log]
    fit_avg  = [e['avg'] for e in log]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(gen, fit_mins, "b",   label="Min")
    ax.plot(gen, fit_maxs, "r",   label="Max")
    ax.plot(gen, fit_avg,  "--k", label="Avg")
    ax.set_xlabel("Generación"); ax.set_ylabel("Fitness")
    ax.set_ylim([0, max(fit_mins) * 2])
    ax.legend(); plt.grid(True)
    ax.set_title("Evolución del fitness")
    return fig


def plot_evolucion_pareto(log):
    """Evolución del frente de Pareto: mínimo de cada objetivo por generación."""
    gen       = list(range(len(log)))
    min_dist  = [e['min'][0] for e in log]
    min_carga = [e['min'][1] for e in log]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Evolución NSGA-II — mínimo de cada objetivo", fontsize=13)

    ax1.plot(gen, min_dist, color="#2196F3", linewidth=1.5)
    ax1.set_xlabel("Generación"); ax1.set_ylabel("Distancia máxima (pasos BFS)")
    ax1.set_title("Mejor distancia máxima"); ax1.grid(True, alpha=0.4)

    ax2.plot(gen, min_carga, color="#F44336", linewidth=1.5)
    ax2.set_xlabel("Generación"); ax2.set_ylabel("Desequilibrio de carga (max − min)")
    ax2.set_title("Mejor equilibrio de carga"); ax2.grid(True, alpha=0.4)

    plt.tight_layout()
    return fig


def plot_evolucion_pareto_pesos(todas, frente=None):
    """Barras de los objetivos finales (dist, deseq) por peso β_d.
    Las soluciones no dominadas se marcan en rojo."""
    from matplotlib.patches import Patch
    todas_s = sorted(todas, key=lambda s: s["peso_dist"])
    pesos   = [s["peso_dist"]     for s in todas_s]
    dists   = [s["dist"]          for s in todas_s]
    deseqs  = [s["desequilibrio"] for s in todas_s]

    if frente is None:
        frente_pesos = set()
        for s in todas:
            dominada = any(
                o["dist"] <= s["dist"] and o["desequilibrio"] <= s["desequilibrio"]
                and (o["dist"] < s["dist"] or o["desequilibrio"] < s["desequilibrio"])
                for o in todas if o is not s
            )
            if not dominada:
                frente_pesos.add(s["peso_dist"])
    else:
        frente_pesos = {s["peso_dist"] for s in frente}

    col_d  = ["#E53935" if p in frente_pesos else "#90CAF9" for p in pesos]
    col_c  = ["#E53935" if p in frente_pesos else "#A5D6A7" for p in pesos]
    xticks = [str(p) for p in pesos]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Suma ponderada — objetivos finales por peso β_d", fontsize=13)

    bars1 = ax1.bar(xticks, dists, color=col_d, edgecolor='black', linewidth=0.7)
    ax1.set_xlabel("β_d (peso distancia)")
    ax1.set_ylabel("Fitness distancia (0.9·D_max + 0.1·D_suma)")
    ax1.set_title("Objetivo: distancia")
    ax1.grid(axis='y', alpha=0.3)
    for bar, v in zip(bars1, dists):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(dists)*0.01,
                 f'{v:.0f}', ha='center', va='bottom', fontsize=8)

    bars2 = ax2.bar(xticks, deseqs, color=col_c, edgecolor='black', linewidth=0.7)
    ax2.set_xlabel("β_d (peso distancia)")
    ax2.set_ylabel("Desequilibrio de carga (max − min)")
    ax2.set_title("Objetivo: equilibrio de carga")
    ax2.grid(axis='y', alpha=0.3)
    for bar, v in zip(bars2, deseqs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(deseqs)*0.01,
                 f'{v:.0f}', ha='center', va='bottom', fontsize=8)

    ax1.legend(handles=[Patch(color='#E53935', label='No dominada'),
                        Patch(color='#90CAF9', label='Dominada')], fontsize=9)
    ax2.legend(handles=[Patch(color='#E53935', label='No dominada'),
                        Patch(color='#A5D6A7', label='Dominada')], fontsize=9)
    plt.tight_layout()
    return fig


def plot_balance_final(ind):
    """Barras de carga y distancia por vehículo + pie chart."""
    pt      = routing.puntos_trash
    rutas   = dividir_rutas(ind)
    dists   = calcular_distancias(rutas)
    cargas  = [sum(pt[p][3] for p in r) for r in rutas]
    fval    = ind.fitness.values[0]
    n_v     = len(rutas)
    colores = ["#4CAF50","#2196F3","#F44336","#FF9800","#9C27B0","#00BCD4"][:n_v]
    labels  = [f"V{i+1}" for i in range(n_v)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Resumen del mejor individuo  |  Fitness = {fval:.2f}",
                 fontsize=14, fontweight="bold", y=1.02)

    for ax, vals, ylabel, title in [
        (axes[0], cargas, "Unidades de carga",  "Carga recogida por vehículo"),
        (axes[1], dists,  "Pasos (BFS)",         "Distancia recorrida por vehículo"),
    ]:
        bars  = ax.bar(labels, vals, color=colores, edgecolor="black", linewidth=0.8)
        media = sum(vals) / n_v
        ax.axhline(media, color="black", linestyle="--", linewidth=1.2,
                   label=f"Media = {media:.1f}")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_title(title); ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(vals) * 1.25)
        ax.legend(fontsize=9); ax.grid(axis="y", linestyle="--", alpha=0.5)

    wedges, texts, autos = axes[2].pie(
        cargas, labels=labels, colors=colores, autopct="%1.1f%%", startangle=90,
        wedgeprops={"edgecolor":"white","linewidth":1.5}
    )
    for at in autos:
        at.set_fontsize(11); at.set_fontweight("bold")
    axes[2].set_title("Proporción de carga total")

    deseq = max(cargas) - min(cargas)
    fig.text(0.5, -0.04,
             f"Desequilibrio (max−min): {deseq:.1f}   |   "
             f"Std carga: {np.std(cargas):.2f}   |   Std distancia: {np.std(dists):.2f}",
             ha="center", fontsize=11, color="#333333")
    plt.tight_layout()
    return fig


# ── Frente de Pareto ──────────────────────────────────────────────────────────

def plot_pareto_front(pop, hof):
    """Scatter del frente de Pareto con tres soluciones representativas marcadas."""
    validos = [ind for ind in pop if ind.fitness.values[0] < 9000]
    frente  = [ind for ind in hof if ind.fitness.values[0] < 9000]

    all_d = [ind.fitness.values[0] for ind in validos]
    all_c = [ind.fitness.values[1] for ind in validos]
    p_d   = [ind.fitness.values[0] for ind in frente]
    p_c   = [ind.fitness.values[1] for ind in frente]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(all_d, all_c, alpha=0.2, s=15, color='gray',
               label='Población')
    ax.scatter(p_d, p_c, s=55, color='crimson', zorder=5,
               label=f'Frente de Pareto ({len(frente)} soluciones)')

    for x, y in sorted(zip(p_d, p_c)):
        pass
    ax.plot([x for x, _ in sorted(zip(p_d, p_c))],
            [y for _, y in sorted(zip(p_d, p_c))],
            'r--', alpha=0.6, linewidth=1.2)

    mejor_dist  = min(frente, key=lambda i: i.fitness.values[0])
    mejor_carga = min(frente, key=lambda i: i.fitness.values[1])
    d_min, d_max = min(p_d), max(p_d)
    c_min, c_max = min(p_c), max(p_c)
    codo = min(frente, key=lambda i: (
        (i.fitness.values[0]-d_min)/(d_max-d_min+1e-9) +
        (i.fitness.values[1]-c_min)/(c_max-c_min+1e-9)
    ))

    for ind, label, color in [
        (mejor_dist,  "Mejor distancia",  "#2196F3"),
        (mejor_carga, "Mejor carga",       "#4CAF50"),
        (codo,        "Equilibrio (codo)", "#FF9800"),
    ]:
        ax.scatter(ind.fitness.values[0], ind.fitness.values[1],
                   s=200, zorder=6, color=color, edgecolors='black',
                   linewidths=1.2, label=label)

    ax.set_xlabel("Distancia máxima (pasos BFS)", fontsize=12)
    ax.set_ylabel("Desequilibrio de carga (max − min)", fontsize=12)
    ax.set_title("Frente de Pareto — Distancia vs Equilibrio de Carga", fontsize=13)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig, mejor_dist, mejor_carga, codo


def plot_pareto_front_pesos(frente, todas=None):
    """Scatter del frente de Pareto aproximado por suma ponderada.
    `frente` son las soluciones no dominadas; `todas` (opcional) se muestra de fondo."""
    fig, ax = plt.subplots(figsize=(10, 6))

    if todas is not None:
        ax.scatter([s["dist"] for s in todas], [s["desequilibrio"] for s in todas],
                   alpha=0.4, s=30, color='gray', zorder=3, label='Todas las soluciones')
        for s in todas:
            ax.annotate(f'β={s["peso_dist"]:.1f}', (s["dist"], s["desequilibrio"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=7, color='gray')

    dists  = [s["dist"]          for s in frente]
    deseqs = [s["desequilibrio"] for s in frente]
    ax.scatter(dists, deseqs, s=60, color='crimson', zorder=5,
               label=f'Frente de Pareto ({len(frente)} soluciones)')
    if len(frente) > 1:
        puntos = sorted(zip(dists, deseqs))
        ax.plot([x for x, _ in puntos], [y for _, y in puntos], 'r--', alpha=0.6, linewidth=1.2)

    sol_dist  = min(frente, key=lambda s: s["dist"])
    sol_carga = min(frente, key=lambda s: s["desequilibrio"])
    d_min, d_max = min(dists), max(dists)
    c_min, c_max = min(deseqs), max(deseqs)
    sol_codo = min(frente, key=lambda s: (
        (s["dist"]          - d_min) / (d_max - d_min + 1e-9) +
        (s["desequilibrio"] - c_min) / (c_max - c_min + 1e-9)
    ))

    offsets = [(-80, -20), (10, 10), (10, -20)]
    for (s, label, color), off in zip([
        (sol_dist,  "Mejor distancia",          "#2196F3"),
        (sol_carga, "Mejor equilibrio de carga", "#4CAF50"),
        (sol_codo,  "Equilibrio (codo)",         "#FF9800"),
    ], offsets):
        ax.scatter(s["dist"], s["desequilibrio"], s=250, zorder=7,
                   color=color, edgecolors='black', linewidths=1.2, label=label)
        ax.annotate(label, (s["dist"], s["desequilibrio"]),
                    textcoords="offset points", xytext=off, fontsize=9,
                    color=color, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color=color, lw=1.2))

    ax.set_xlabel("Fitness distancia (0.9·D_max + 0.1·D_suma)", fontsize=12)
    ax.set_ylabel("Desequilibrio de carga (max − min)", fontsize=12)
    ax.set_title("Frente de Pareto — Distancia vs Equilibrio de Carga\n(suma ponderada)", fontsize=13)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig, sol_dist["individual"], sol_carga["individual"], sol_codo["individual"]


# ── Animación HTML ────────────────────────────────────────────────────────────

def generar_animacion_html(ind, scenario="combined", output_dir="Contents/Images"):
    """Genera una animación HTML interactiva tick a tick."""
    bm    = routing.base_matrix
    pt    = routing.puntos_trash
    pa    = routing.puntos_all
    nig   = routing.nodos_iniciales_global

    timelines  = construir_timeline(ind)
    rutas      = dividir_rutas(ind)
    distancias = calcular_distancias(rutas)
    cargas     = [sum(pt[p][3] for p in r) for r in rutas]

    n_v   = len(timelines)
    max_t = max(len(t) for t in timelines)
    ext   = [t + [t[-1]] * (max_t - len(t)) for t in timelines]

    trash_coords = {(int(p[1]), int(p[2])) for p in pt}
    collected_map, seen = {}, set()
    for t in range(max_t):
        for i in range(n_v):
            pos = (int(ext[i][t][0]), int(ext[i][t][1]))
            if pos in trash_coords and pos not in seen:
                collected_map[pos] = t
                seen.add(pos)

    rows, cols     = bm.shape
    map_data       = bm.tolist()
    tl_json        = [[[int(r), int(c)] for r, c in tl] for tl in ext]
    trash_json     = [[int(p[1]), int(p[2]), float(p[3])] for p in pt]
    coll_json      = [[r, c, t] for (r, c), t in collected_map.items()]
    colors         = ["#00cc44","#2196F3","#F44336","#00BCD4","#9C27B0","#FF9800"][:n_v]
    fitness_val    = ind.fitness.values[0]

    stats_html = "".join(
        f'<div class="stat-box"><div class="label" style="color:{colors[i]}">'
        f'Vehículo {i+1}</div><div class="value">{distancias[i]:.0f} pasos</div>'
        f'<div class="label">Carga: {cargas[i]:.1f}</div></div>'
        for i in range(n_v)
    )

    html = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="UTF-8">
<title>Animación VRP – {scenario.upper()}</title>
<style>
body{{font-family:Arial,sans-serif;background:#1a1a2e;color:#eee;margin:0;padding:20px}}
h1{{text-align:center;color:#00d4ff;margin-bottom:4px}}
.sub{{text-align:center;color:#aaa;font-size:13px;margin-bottom:10px}}
canvas{{display:block;margin:0 auto;border:2px solid #00d4ff;border-radius:4px}}
.controls{{text-align:center;margin:12px 0}}
button{{background:#0f3460;color:#fff;border:1px solid #00d4ff;padding:7px 16px;
        margin:0 4px;cursor:pointer;border-radius:4px;font-size:13px}}
button:hover{{background:#00d4ff;color:#000}}
.stats{{display:flex;justify-content:center;gap:24px;margin-top:14px;flex-wrap:wrap}}
.stat-box{{background:#0f3460;padding:10px 18px;border-radius:6px;text-align:center;
           border:1px solid #00d4ff33}}
.stat-box .label{{font-size:11px;color:#aaa}}
.stat-box .value{{font-size:17px;font-weight:bold;color:#00d4ff}}
.legend{{display:flex;justify-content:center;gap:18px;margin:8px 0;flex-wrap:wrap}}
.legend-item{{display:flex;align-items:center;gap:5px;font-size:12px}}
.ldot{{width:12px;height:12px;border-radius:50%}}
#prog{{text-align:center;color:#888;font-size:12px;margin-top:6px}}
</style></head><body>
<h1>Animación VRP &mdash; {scenario.upper()}</h1>
<div class="sub">Fitness: {fitness_val:.2f} &nbsp;|&nbsp; Vehículos: {n_v} &nbsp;|&nbsp; Pasos: {max_t}</div>
<div class="legend" id="legend"></div>
<canvas id="cv"></canvas>
<div id="prog">Tick: 0 / {max_t-1}</div>
<div class="controls">
  <button onclick="togglePlay()" id="playBtn">&#9654; Play</button>
  <button onclick="step(-1)">&#8592; &minus;1</button>
  <button onclick="step(1)">+1 &#8594;</button>
  <button onclick="doReset()">&#8635; Reset</button>
  <label style="margin-left:14px;font-size:12px">
    Velocidad: <input type="range" id="spd" min="1" max="60" value="15" style="vertical-align:middle">
  </label>
</div>
<div class="stats">{stats_html}</div>
<script>
const MAP={json.dumps(map_data)};
const TL={json.dumps(tl_json)};
const TRASH={json.dumps(trash_json)};
const COLL={json.dumps(coll_json)};
const COLORS={json.dumps(colors)};
const N_V={n_v},MAX_T={max_t},ROWS={rows},COLS={cols};
const collTick=new Map();
COLL.forEach(([r,c,t])=>collTick.set(r+','+c,t));
const cv=document.getElementById('cv');
const ctx=cv.getContext('2d');
const mxW=window.innerWidth-40;
const mxH=window.innerHeight-320;
const cs=Math.max(4,Math.min(Math.floor(mxW/COLS),Math.floor(mxH/ROWS)));
cv.width=COLS*cs;cv.height=ROWS*cs;
const mc=document.createElement('canvas');mc.width=cv.width;mc.height=cv.height;
const mctx=mc.getContext('2d');
for(let r=0;r<ROWS;r++)for(let c=0;c<COLS;c++){{
  mctx.fillStyle=MAP[r][c]===1?'#dff3ff':'#c8a870';
  mctx.fillRect(c*cs,r*cs,cs,cs);
}}
const leg=document.getElementById('legend');
COLORS.forEach((col,i)=>{{
  const d=document.createElement('div');d.className='legend-item';
  d.innerHTML=`<div class="ldot" style="background:${{col}}"></div> Vehículo ${{i+1}}`;
  leg.appendChild(d);
}});
const td=document.createElement('div');td.className='legend-item';
td.innerHTML='<div class="ldot" style="background:#ff9800"></div> Basura';
leg.appendChild(td);
let tick=0,playing=false,lastTs=0;
const TRAIL=40;
function draw(t){{
  ctx.drawImage(mc,0,0);
  TRASH.forEach(([r,c])=>{{
    const ct=collTick.get(r+','+c);
    if(ct===undefined||ct>t){{
      const sz=Math.max(2,cs*0.55);
      ctx.fillStyle='#ff9800';ctx.beginPath();
      ctx.arc(c*cs+cs/2,r*cs+cs/2,sz/2,0,2*Math.PI);ctx.fill();
    }}
  }});
  for(let i=0;i<N_V;i++){{
    const s=Math.max(0,t-TRAIL);
    ctx.lineWidth=Math.max(1,cs*0.4);ctx.strokeStyle=COLORS[i];ctx.globalAlpha=0.2;
    ctx.beginPath();
    for(let k=s;k<=t;k++){{
      const[r,c]=TL[i][k];
      k===s?ctx.moveTo(c*cs+cs/2,r*cs+cs/2):ctx.lineTo(c*cs+cs/2,r*cs+cs/2);
    }}
    ctx.stroke();ctx.globalAlpha=1;
  }}
  const vsz=Math.max(3,cs*0.85);
  for(let i=0;i<N_V;i++){{
    const[r,c]=TL[i][t];
    const x=c*cs+cs/2,y=r*cs+cs/2;
    ctx.fillStyle=COLORS[i];ctx.strokeStyle='#fff';ctx.lineWidth=1;
    ctx.beginPath();ctx.arc(x,y,vsz/2,0,2*Math.PI);ctx.fill();ctx.stroke();
    if(cs>=6){{
      ctx.fillStyle='#fff';ctx.font=`bold ${{Math.max(7,cs*0.55)}}px Arial`;
      ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(i+1,x,y);
    }}
  }}
  document.getElementById('prog').textContent=`Tick: ${{t}} / ${{MAX_T-1}}`;
}}
function step(d){{if(playing)togglePlay();tick=Math.max(0,Math.min(MAX_T-1,tick+d));draw(tick);}}
function doReset(){{if(playing)togglePlay();tick=0;draw(0);}}
function togglePlay(){{
  playing=!playing;
  document.getElementById('playBtn').textContent=playing?'⏸ Pausa':'▶ Play';
  if(playing)requestAnimationFrame(loop);
}}
function loop(ts){{
  if(!playing)return;
  const fps=parseInt(document.getElementById('spd').value);
  if(ts-lastTs>=1000/fps){{lastTs=ts;tick++;if(tick>=MAX_T){{tick=MAX_T-1;togglePlay();}}draw(tick);}}
  requestAnimationFrame(loop);
}}
draw(0);
</script></body></html>"""

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"animacion_{scenario}.html")
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"Animación guardada: {path}")
    return path
