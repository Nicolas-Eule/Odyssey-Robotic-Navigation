"""
nsga3.py - NSGA-III (Deb y Jain, 2014) para variables reales.

Cruce SBX, mutacion polinomica, ordenamiento no dominado, normalizacion por
puntos extremos y seleccion por nichos sobre direcciones de Das-Dennis.
Generaliza el optimizador del proyecto original (ProyectoVisionMaquina).
"""
import numpy as np


def das_dennis(m, p):
    def rec(q, r):
        if q == 1:
            return [[r]]
        return [[i] + s for i in range(r + 1) for s in rec(q - 1, r - i)]
    return np.array(rec(m, p)) / p


def frentes(F):
    n = len(F)
    dom = (F[:, None] <= F[None]).all(2) & (F[:, None] < F[None]).any(2)
    c = dom.sum(0)
    out, vivos = [], np.ones(n, bool)
    while vivos.any():
        f = np.where(vivos & (c == 0))[0]
        out.append(f)
        vivos[f] = False
        c = c - dom[f].sum(0)
    return out


def _normaliza(F):
    z = F.min(0)
    G = F - z
    m = F.shape[1]
    W = np.eye(m) + 1e-6
    E = G[[np.argmin((G / w).max(1)) for w in W]]
    try:
        a = 1 / np.linalg.solve(E, np.ones(m))
        if not np.isfinite(a).all() or (a <= 1e-9).any():
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        a = np.maximum(G.max(0), 1e-9)
    return G / a


def nsga3(f, lo, hi, generaciones=25, particiones=6, semilla=0, eta_c=20, eta_m=20):
    """Minimiza f: R^d -> R^m. Devuelve (X, F, historial) del ultimo frente 0."""
    rng = np.random.default_rng(semilla)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    d = len(lo)
    m = len(f(lo))
    Z = das_dennis(m, particiones)
    n = len(Z) + len(Z) % 2
    X = lo + rng.random((n, d)) * (hi - lo)
    F = np.array([f(x) for x in X])
    hist = [F.copy()]
    U = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    for _ in range(generaciones):
        P = X[rng.permutation(n)]
        Q = P.copy()
        for i in range(0, n, 2):                         # SBX
            u = rng.random(d)
            b = np.where(u <= .5, (2 * u) ** (1 / (eta_c + 1)), (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
            b = np.where(rng.random(d) < .5, b, 1.0)
            a, c = P[i], P[i + 1]
            Q[i], Q[i + 1] = .5 * ((1 + b) * a + (1 - b) * c), .5 * ((1 - b) * a + (1 + b) * c)
        u = rng.random((n, d))                           # mutacion polinomica
        dl = np.where(u < .5, (2 * u) ** (1 / (eta_m + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
        Q = np.clip(np.where(rng.random((n, d)) < 1 / d, Q + dl * (hi - lo), Q), lo, hi)
        X, F = np.vstack([X, Q]), np.vstack([F, [f(x) for x in Q]])
        sel, ult = [], None
        for fr in frentes(F):
            if len(sel) + len(fr) > n:
                ult = fr
                break
            sel += list(fr)
        if ult is not None and len(sel) < n:
            S = np.array(sel + list(ult))
            G = _normaliza(F[S])
            pr = G @ U.T
            D = np.sqrt(np.maximum((G ** 2).sum(1, keepdims=True) - pr ** 2, 0))
            asoc, dist = D.argmin(1), D.min(1)
            cu = np.bincount(asoc[:len(sel)], minlength=len(Z))
            disp = list(range(len(sel), len(S)))
            while len(sel) < n:
                nichos = {asoc[i] for i in disp}
                k = min(nichos, key=lambda q: (cu[q], rng.random()))
                cand = [i for i in disp if asoc[i] == k]
                i = min(cand, key=lambda q: dist[q]) if cu[k] == 0 else cand[rng.integers(len(cand))]
                sel.append(S[i])
                disp.remove(i)
                cu[k] += 1
        X, F = X[sel], F[sel]
        hist.append(F.copy())
    f0 = frentes(F)[0]
    return X[f0], F[f0], hist
