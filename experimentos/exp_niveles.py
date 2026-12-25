"""
Experimento D - Que tan buenos son los niveles C1..C4.

NSGA-III busca configuraciones (rayos, poblacion, generaciones, puntos por
objeto) que minimicen a la vez falso paso, falso bloqueo y operaciones. Los
niveles fijados a mano se comparan contra ese frente en escenas no usadas.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from navegacion_adaptativa.nsga3 import frentes, nsga3
from navegacion_adaptativa.nucleo import (ANCHOS, NIVELES, NX, OP_PUNTO, RES, ROBOTS, depurar,
                                          generar_terreno, mapa_rho, medir, reconstruir, semilla)

SAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "resultados")


def escenas(s0, n):
    L = []
    for q in range(n):
        e = q % 3
        ny = ANCHOS[e]
        rb = list(ROBOTS.values())[q % 5]
        H, _ = generar_terreno(e, ny, 0.3 + 0.6 * ((q * 7) % 10) / 9, semilla(s0 + q))
        rt = np.full(NX * ny, -1.0)
        mapa_rho(H, np.ones(NX * ny, np.int64), NX, ny, rb, 65, 95, rt)
        L.append((H, ny, rb, rt, s0 + q))
    return L


def evaluar(cfg, E):
    """Tres barridos separados 0,5 m; error de clasificacion en los 3 m siguientes."""
    r, pop, gen, cap = int(10 ** cfg[0]), int(cfg[1]), int(cfg[2]), int(cfg[3])
    fp = fb = nv = nl = ops = 0
    for H, ny, rb, rt, sd in E:
        N = NX * ny
        s = semilla(sd + 99)
        sz, z1, z2, h = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
        sn, con = np.zeros(N, np.int64), np.zeros(N, np.int64)
        pr = np.zeros((80, 11))
        for x in (5.05, 5.55, 6.05):
            medir(H, NX, ny, x, ny * RES / 2 + .05, r, 0, np.zeros(1, np.int64), 0, s, sz, sn, z1, z2, rb[0])
        depurar(sz, sn, z1, z2, NX, ny, 45, 111, h, con, 1)
        _, o = reconstruir(h, con, NX, ny, 45, 111, 6.05, ny * RES / 2, pop, gen, cap, 0, s, pr, 0)
        rho = np.full(N, -1.0)
        o += mapa_rho(h, con, NX, ny, rb, 45, 111, rho) + 3 * r * OP_PUNTO
        m = rt >= 0
        libre, malo = m & (rt <= 1), m & (rt > 1)
        fp += (malo & (rho <= 1)).sum(); nv += malo.sum()      # incluye lo no medido
        fb += (libre & (rho > 1)).sum(); nl += libre.sum()
        ops += o
    return np.array([fp / nv, fb / nl, np.log10(ops / len(E))])


if __name__ == "__main__":
    A, B = escenas(0, 15), escenas(3000, 45)
    X, F, h = nsga3(lambda c: evaluar(c, A), [1.7, 6, 2, 20], [3.75, 48, 60, 200], 20, 6, 1)
    filas = [["nsga3", int(10 ** x[0]), int(x[1]), int(x[2]), int(x[3])] + list(evaluar(x, B)) for x in X]
    filas += [["C%d" % i] + [int(v) for v in NIVELES[i]] +
              list(evaluar([np.log10(NIVELES[i][0]) + 1e-9, *NIVELES[i][1:]], B)) for i in range(1, 5)]
    G = np.array([f[5:] for f in filas], float)
    nd = set(frentes(G)[0])
    with open(os.path.join(SAL, "d_niveles.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["origen", "rayos", "poblacion", "generaciones", "puntos", "falso_paso", "falso_bloqueo", "log10_ops", "no_dominado"])
        for i, q in enumerate(filas):
            w.writerow(q[:5] + ["%.4f" % v for v in q[5:]] + [int(i in nd)])
    for i, q in enumerate(filas):
        print(q[:5], np.round(q[5:], 3).tolist(), "ND" if i in nd else "")
