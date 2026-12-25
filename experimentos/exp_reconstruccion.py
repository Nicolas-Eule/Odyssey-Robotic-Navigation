"""
Experimento A - Reconstruccion de obstaculos con metaheuristicas.

A1. Siete clases de objeto vistas desde uno o tres puntos, dos sensores, cuatro
    densidades y cinco presupuestos de evaluaciones. Metricas: IoU volumetrica
    y de planta contra el solido verdadero.
"""
import csv
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from navegacion_adaptativa.nucleo import (NX, RES, _sello, ajustar, altura_primitiva, aptitud,
                                          depurar, medir, semilla)

SAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "resultados")
OBJ = {"camilla": (1.0, 0.40, 0.90, 0), "silla": (0.45, 0.32, 0.90, 0), "carro": (0.40, 0.25, 1.0, 0),
       "senal": (0.20, 0.15, 0.60, 0), "roca": (0.50, 0.38, 0.40, 1), "piedra": (0.28, 0.22, 0.20, 1),
       "hoyo": (0.50, 0.38, 0.25, 2)}
SENS = ("lidar", "estereo")
RAYOS = (60, 150, 400, 1200)
PRES = (100, 250, 500, 1000, 2000)
NY = 60


def cma(P, n, lo, hi, esc, pres, rng):
    """CMA-ES (mu/mu_w, lambda) en el cubo unidad, segun Hansen (2016)."""
    N = 7
    lam = 4 + int(3 * math.log(N)); mu = lam // 2
    w = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); mue = 1 / (w ** 2).sum()
    cc = (4 + mue / N) / (N + 4 + 2 * mue / N); cs = (mue + 2) / (N + mue + 5)
    c1 = 2 / ((N + 1.3) ** 2 + mue)
    cmu = min(1 - c1, 2 * (mue - 2 + 1 / mue) / ((N + 2) ** 2 + mue))
    dm = 1 + 2 * max(0, math.sqrt((mue - 1) / (N + 1)) - 1) + cs
    chi = math.sqrt(N) * (1 - 1 / (4 * N) + 1 / (21 * N * N))
    m = np.full(N, .5); sg = .3; C = np.eye(N); ps = np.zeros(N); pc = np.zeros(N)
    mejor, fm, ev, g = None, 1e9, 0, 0
    while ev + lam <= pres:
        g += 1
        d2, B = np.linalg.eigh(C); d = np.sqrt(np.maximum(d2, 1e-14))
        Z = rng.normal(size=(lam, N)); Y = Z * d @ B.T
        X = np.clip(m + sg * Y, 0, 1)
        F = np.array([aptitud(lo + x * (hi - lo), P, n, esc) for x in X]); ev += lam
        o = np.argsort(F)
        if F[o[0]] < fm:
            fm = F[o[0]]; mejor = lo + X[o[0]] * (hi - lo)
        Ys = (X[o[:mu]] - m) / sg; yw = w @ Ys; m = m + sg * yw
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mue) * (B @ ((B.T @ yw) / d))
        hs = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * g)) < (1.4 + 2 / (N + 1)) * chi
        pc = (1 - cc) * pc + hs * math.sqrt(cc * (2 - cc) * mue) * yw
        C = (1 - c1 - cmu) * C + c1 * np.outer(pc, pc) + cmu * (Ys.T * w) @ Ys
        sg = min(1.0, sg * math.exp(cs / dm * (np.linalg.norm(ps) / chi - 1)))
    return mejor


def caja_minima(Q, amp):
    """Linea base sin optimizacion: rectangulo de area minima + altura mediana alta."""
    mejor = None
    for a in np.linspace(0, math.pi / 2, 46)[:-1]:
        c, s = math.cos(a), math.sin(a)
        u = Q[:, 0] * c + Q[:, 1] * s; v = -Q[:, 0] * s + Q[:, 1] * c
        A = (np.ptp(u) + RES) * (np.ptp(v) + RES)
        if mejor is None or A < mejor[0]:
            um, vm = (u.max() + u.min()) / 2, (v.max() + v.min()) / 2
            mejor = (A, np.array([um * c - vm * s, um * s + vm * c, (np.ptp(u) + RES) / 2,
                                  (np.ptp(v) + RES) / 2, a, amp, 8.0]))
    return mejor[1]


def iou(g, cx, cy, a, b, yaw, h, forma):
    q = np.arange(-1.6, 1.6, 0.04)
    X, Y = np.meshgrid(cx + q, cy + q)
    c, s = math.cos(yaw), math.sin(yaw)
    U = ((X - cx) * c + (Y - cy) * s) / a; V = (-(X - cx) * s + (Y - cy) * c) / b
    if forma == 0:
        T = np.where((abs(U) <= 1) & (abs(V) <= 1), h, 0.0)
    else:
        T = h * np.sqrt(np.maximum(0, 1 - U * U - V * V)) * (1 if forma == 1 else -1)
    E = np.array([altura_primitiva(g, x, y) for x, y in zip(X.ravel(), Y.ravel())]).reshape(X.shape)
    igual = np.sign(T) * np.sign(E) > 0
    inter = np.where(igual, np.minimum(abs(T), abs(E)), 0).sum()
    un = np.where(igual, np.maximum(abs(T), abs(E)), abs(T) + abs(E)).sum()
    pt, pe = abs(T) > 0.03, abs(E) > 0.03
    return inter / un, (pt & pe).sum() / max(1, (pt | pe).sum())


def escena(tipo, sensor, rayos, sd, vistas):
    rng = np.random.default_rng([sd, list(OBJ).index(tipo)])
    a, b, h, forma = OBJ[tipo]
    k = rng.uniform(0.85, 1.15, 3); a, b, h = a * k[0], b * k[1], h * k[2]
    yaw = rng.uniform(0, math.pi)
    x0, y0 = 2.05, 3.05
    cx = x0 + rng.uniform(1.8, 3.2); cy = y0 + rng.uniform(-0.6, 0.6)
    H = np.zeros(NX * NY); _sello(H, H.copy(), NX, NY, cx, cy, a, b, yaw, h, forma)
    s = semilla(sd * 7919 + rayos)
    N = NX * NY
    sz, z1, z2 = np.zeros(N), np.zeros(N), np.zeros(N); sn = np.zeros(N, np.int64)
    reg = np.array([i * NY + j for i in range(NX) for j in range(NY)
                    if abs((i + .5) * RES - cx) < a + .3 and abs((j + .5) * RES - cy) < a + .3], np.int64)
    # tres vistas: de frente, a mitad de camino y al costado, como al rodear el objeto
    lado = 1 if cy < y0 else -1
    pos = [(x0, y0)] if vistas == 1 else [(x0, y0), ((x0 + cx) / 2, cy + lado * 1.2), (cx + 0.3, cy + lado * 1.6)]
    for (px, py) in pos:
        medir(H, NX, NY, px, py, rayos // len(pos), sensor, reg, len(reg), s, sz, sn, z1, z2, 0.1)
    hh, con = np.zeros(N), np.zeros(N, np.int64)
    depurar(sz, sn, z1, z2, NX, NY, 0, NX, hh, con, 1)
    c = np.where(con == 1)[0]
    Q = np.stack([(c // NY + .5) * RES, (c % NY + .5) * RES, hh[c]], 1)
    Q = Q[(abs(Q[:, 0] - cx) < 1.7) & (abs(Q[:, 1] - cy) < 1.7)]
    return Q, (cx, cy, a, b, yaw, h, forma)


def limites(Q):
    o = Q[abs(Q[:, 2]) > 0.05]
    if len(o) < 4:
        return None
    sg = 1 if np.median(o[:, 2]) > 0 else -1
    o = o[o[:, 2] * sg > 0]
    amp = abs(o[:, 2]).max()
    c = (o[:, :2].max(0) + o[:, :2].min(0)) / 2; lado = np.ptp(o[:, :2], 0).max() + RES
    M = 0.5 * lado + 0.25
    lo = np.array([c[0] - .4, c[1] - .4, .08, .08, 0, .6 * amp if sg > 0 else -1.3 * amp, 2.0])
    hi = np.array([c[0] + .4, c[1] + .4, M, M, math.pi, 1.3 * amp if sg > 0 else -.6 * amp, 8.0])
    return lo, hi, max(.06, .5 * amp), o, sg * np.percentile(abs(o[:, 2]), 80)


ALG = ("caja_minima", "aleatoria", "nelder_mead", "AG", "ED", "PSO", "CMA-ES")


def resolver(alg, Q, L, pres, sd):
    lo, hi, esc, o, amp = L
    n = len(Q); rng = np.random.default_rng(sd)
    if alg == "caja_minima":
        return caja_minima(o, amp)
    if alg == "aleatoria":
        X = lo + rng.random((pres, 7)) * (hi - lo)
        return X[np.argmin([aptitud(x, Q, n, esc) for x in X])]
    if alg == "nelder_mead":                           # local, arrancando de la caja minima
        g0 = np.clip(caja_minima(o, amp), lo, hi)
        f = lambda x: aptitud(np.clip(lo + x * (hi - lo), lo, hi), Q, n, esc)
        r = minimize(f, (g0 - lo) / (hi - lo), method="Nelder-Mead", options=dict(maxfev=pres))
        return np.clip(lo + r.x * (hi - lo), lo, hi)
    if alg == "CMA-ES":
        return cma(Q, n, lo, hi, esc, pres, rng)
    pop = 20
    return ajustar(Q, n, lo, hi, esc, pop, pres // pop - 1, ("AG", "ED", "PSO").index(alg), semilla(sd))[0]


def tarea(a):
    tipo, isen, rayos, sd, vis = a
    Q, v = escena(tipo, isen, rayos, sd, vis)
    L = limites(Q)
    F = []
    for alg in ALG:
        for pres in PRES:
            if alg == "caja_minima" and pres != PRES[0]:
                continue
            if L is None:
                F.append((tipo, SENS[isen], vis, rayos, sd, alg, pres, len(Q), 0.0, 0.0, 0.0)); continue
            t = time.perf_counter()
            g = resolver(alg, Q, L, pres, sd + 31)
            ms = 1e3 * (time.perf_counter() - t)
            vol, pla = iou(g, *v)
            F.append((tipo, SENS[isen], vis, rayos, sd, alg, pres, len(Q), round(vol, 4), round(pla, 4), round(ms, 3)))
    return F


if __name__ == "__main__":
    from multiprocessing import Pool
    ns = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    T = [(t, i, r, 2000 + s, vis) for t in OBJ for i in (0, 1) for r in RAYOS for s in range(ns) for vis in (1, 3)]
    tarea(T[0]); t = time.time()
    with Pool(os.cpu_count()) as P:
        R = [f for F in P.map(tarea, T, chunksize=4) for f in F]
    with open(os.path.join(SAL, "a1_primitivas.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["objeto", "sensor", "vistas", "rayos", "semilla", "algoritmo", "evaluaciones", "celdas", "iou", "iou_planta", "ms"])
        w.writerows(R)
    print("A1:", len(R), "ajustes en %.0f s" % (time.time() - t))
    for alg in ALG:
        print("%-12s" % alg, [round(float(np.mean([f[8] for f in R if f[5] == alg and f[6] == p])), 3) for p in PRES if any(f[5] == alg and f[6] == p for f in R)])
