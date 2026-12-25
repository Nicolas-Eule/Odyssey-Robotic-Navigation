"""
Experimento B - Optimizacion distribuida en red.

B1. Problema cuadratico con optimo conocido: verifica que cada implementacion
    se comporta como predice la teoria.
B2. Trayectoria sobre mapas de transitabilidad: iteraciones, comunicacion y
    desacuerdo por metodo, topologia, numero de nodos y perdida de enlaces.
El paso de cada metodo se elige en un conjunto de ajuste (semillas 0-19) y se
evalua en otro (semillas 1000-1039).
"""
import csv
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from navegacion_adaptativa.mision import costo_rho
from navegacion_adaptativa.nucleo import (ANCHOS, ESCENAS, METODOS, NX, RES, ROBOTS, astar,
                                          campo_suave, generar_terreno, mapa_rho,
                                          optimizar_tray, pesos_metropolis, semilla)

SAL = os.path.join(os.path.dirname(__file__), "..", "resultados")
K = 16


def topologia(nombre, m):
    A = np.zeros((m, m), dtype=np.int64)
    if nombre == "completa":
        A[:] = 1
        np.fill_diagonal(A, 0)
        return A
    for i in range(m - 1):
        A[i, i + 1] = A[i + 1, i] = 1
    if nombre == "anillo":
        A[0, m - 1] = A[m - 1, 0] = 1
    if nombre == "malla":
        A[:] = 0
        c = int(np.ceil(np.sqrt(m)))
        for i in range(m):
            for j in (i + 1 if (i + 1) % c else -1, i + c):
                if 0 < j < m:
                    A[i, j] = A[j, i] = 1
    return A


# ------------------------------------------------------------------ B1
def b1():
    rng = np.random.default_rng(0)
    m, n, T = 10, 6, 400
    Q = []
    for _ in range(m):
        M = rng.normal(size=(n, n))
        Q.append(M @ M.T / n + 0.3 * np.eye(n))
    c = rng.normal(size=(m, n)) * 3
    xs = np.linalg.solve(sum(Q), sum(Q[i] @ c[i] for i in range(m)))
    g = lambda X: np.array([Q[i] @ (X[i] - c[i]) for i in range(m)])
    L = max(np.linalg.eigvalsh(q)[-1] for q in Q)
    filas = []
    for top in ("camino", "anillo", "completa"):
        A = topologia(top, m)
        W = pesos_metropolis(A, m)
        lam2 = np.sort(np.abs(np.linalg.eigvalsh(W)))[-2]
        a = 0.35 / L
        err = lambda X: np.linalg.norm(X - xs) / np.linalg.norm(np.tile(xs, (m, 1)))
        X = c.copy()                                    # consenso de optimos locales
        for t in range(T):
            filas.append((top, lam2, "consenso", t, err(X)))
            X = W @ X
        X = np.zeros((m, n))
        for t in range(T):
            filas.append((top, lam2, "dgd", t, err(X)))
            X = W @ X - a * g(X)
        X = np.zeros((m, n))
        for t in range(T):
            filas.append((top, lam2, "dgd_decreciente", t, err(X)))
            X = W @ X - a / np.sqrt(t + 1) * g(X)
        X = np.zeros((m, n)); G = g(X); Y = G.copy()
        for t in range(T):
            filas.append((top, lam2, "diging", t, err(X)))
            X = W @ X - 0.4 * a * Y
            G2 = g(X); Y = W @ Y + G2 - G; G = G2
        Xp = np.zeros((m, n)); Gp = g(Xp); X = W @ Xp - a * Gp
        filas.append((top, lam2, "extra", 0, err(Xp)))
        for t in range(1, T):
            filas.append((top, lam2, "extra", t, err(X)))
            G = g(X)
            Xn = X + W @ X - 0.5 * (Xp + W @ Xp) - a * (G - Gp)
            Xp, X, Gp = X, Xn, G
        rho = 0.5
        X = np.zeros((m, n)); U = np.zeros((m, n)); d = A.sum(1)
        inv = [np.linalg.inv(Q[i] + 2 * rho * d[i] * np.eye(n)) for i in range(m)]
        for t in range(T):
            filas.append((top, lam2, "admm", t, err(X)))
            S = rho * (d[:, None] * X + A @ X)
            X = np.array([inv[i] @ (Q[i] @ c[i] - U[i] + S[i]) for i in range(m)])
            U = U + rho * (d[:, None] * X - A @ X)
    with open(os.path.join(SAL, "b1_cuadratico.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["topologia", "lambda2", "metodo", "iteracion", "error"])
        w.writerows([(a, round(b, 5), c_, t, "%.6g" % e) for a, b, c_, t, e in filas])
    for top in ("camino", "anillo", "completa"):
        print(top, {me: "%.1e" % [e for a, _, q, t, e in filas if a == top and q == me][-1]
                    for me in ("consenso", "dgd", "dgd_decreciente", "diging", "extra", "admm")})


# ------------------------------------------------------------------ B2
def problema(sd):
    """Ventana de 4 m de una ruta A* sobre el mapa verdadero de transitabilidad."""
    r = np.random.default_rng(sd)
    while True:
        e = list(ESCENAS)[r.integers(3)]
        rb = list(ROBOTS)[r.integers(5)]
        ny = ANCHOS[ESCENAS[e]]
        H, _ = generar_terreno(ESCENAS[e], ny, float(r.uniform(0.3, 0.8)), semilla(r.integers(1 << 30)))
        rho = np.zeros(NX * ny)
        mapa_rho(H, np.ones(NX * ny, dtype=np.int64), NX, ny, ROBOTS[rb], 0, NX, rho)
        cos = np.array([-1.0 if q > 1 else costo_rho(q) for q in rho])
        ini = 10 * ny + ny // 2
        cos[ini] = abs(cos[ini])
        pa = np.zeros(NX * ny, dtype=np.int64)
        ok, _ = astar(cos, NX, ny, ini, (NX - 10) * ny + ny // 2, pa)
        if not ok:
            continue
        cel, k = [], (NX - 10) * ny + ny // 2
        while k != -1:
            cel.append(k); k = pa[k]
        cel = cel[::-1]
        a = int(r.integers(0, len(cel) - 42))
        P = np.array([[(k // ny + .5) * RES, (k % ny + .5) * RES] for k in cel[a:a + 41]])
        q = np.linspace(0, 40, K)
        X0 = np.stack([np.interp(q, np.arange(41), P[:, d]) for d in (0, 1)], 1).ravel()
        return X0, campo_suave(cos, NX, ny, 0, NX), ny


def referencia(X0, F, ny):
    """Descenso centralizado largo desde la misma semilla: minimo local de comparacion."""
    A = np.zeros((1, 1), dtype=np.int64)
    tr = np.zeros(4000)
    optimizar_tray(X0, K, F, NX, ny, 2, A, 1, 4000, 0.002, semilla(1), tr, 0.0)
    return tr.min()


def corre(P, met, A, m, T, alfa, perdida, sd):
    X0, F, ny, Jr, J0 = P
    tr = np.zeros(T)
    x, des, com = optimizar_tray(X0, K, F, NX, ny, met, A, m, T, alfa, semilla(sd), tr, perdida)
    bre = (tr - Jr) / max(J0 - Jr, 1e-9)               # 1 = semilla A*, 0 = referencia
    q = np.where(bre <= 0.10)[0]
    return bre[-1] if np.isfinite(bre[-1]) else 99.0, (q[0] + 1 if len(q) else -1), des, com


def cargar(sems):
    L = []
    for sd in sems:
        X0, F, ny = problema(sd)
        Jr = referencia(X0, F, ny)
        tr = np.zeros(1)
        optimizar_tray(X0, K, F, NX, ny, 2, np.zeros((1, 1), dtype=np.int64), 1, 1, 1e-12, semilla(1), tr, 0.0)
        if tr[0] - Jr > 0.05:
            L.append((X0, F, ny, Jr, tr[0]))
    return L


def b2():
    aj = cargar(range(20))
    ev = cargar(range(1000, 1040))
    print("problemas de ajuste / evaluacion:", len(aj), len(ev))
    T = 200
    pasos = {}
    A = topologia("anillo", 6)
    for met in range(1, 6):
        mejor = None
        for al in (0.001, 0.002, 0.004, 0.008, 0.012, 0.018, 0.027):
            v = np.mean([min(corre(p, met, A, 6, T, al, 0.0, 1)[0], 5) for p in aj])
            if mejor is None or v < mejor[0]:
                mejor = (v, al)
        pasos[met] = mejor[1]
        print("paso", METODOS[met], mejor)
    pasos[6] = 0.01
    filas = []
    casos = [("anillo", 6, 0.0), ("camino", 6, 0.0), ("malla", 6, 0.0), ("completa", 6, 0.0),
             ("anillo", 3, 0.0), ("anillo", 12, 0.0), ("anillo", 24, 0.0),
             ("anillo", 6, 0.1), ("anillo", 6, 0.3), ("anillo", 6, 0.5)]
    for (top, m, pe) in casos:
        A = topologia(top, m)
        for met in range(1, 7):
            if met == 6 and (top, m, pe) != casos[0]:
                continue
            for i, p in enumerate(ev):
                r = corre(p, met, A, m, T, pasos[met], pe, 100 + i)
                filas.append((top, m, pe, METODOS[met], pasos[met], i, "%.5f" % r[0], r[1],
                              "%.5g" % r[2], int(r[3])))
    with open(os.path.join(SAL, "b2_trayectorias.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["topologia", "nodos", "perdida", "metodo", "paso", "problema", "brecha_final",
                    "iter_10pct", "desacuerdo", "escalares"])
        w.writerows(filas)
    for c in casos:
        for met in METODOS[1:]:
            q = [f for f in filas if f[:3] == c and f[3] == met]
            if q:
                b = np.array([float(f[6]) for f in q]); it = np.array([f[7] for f in q])
                print(c, "%-9s" % met, "brecha med %.3f p90 %.2f" % (np.median(b), np.percentile(b, 90)),
                      "llegan %.0f%%" % (100 * (it > 0).mean()),
                      "iter %s" % (np.median(it[it > 0]) if (it > 0).any() else "-"),
                      "desac %.3g" % np.median([float(f[8]) for f in q]), "esc", q[0][9])


if __name__ == "__main__":
    os.makedirs(SAL, exist_ok=True)
    b1()
    b2()
