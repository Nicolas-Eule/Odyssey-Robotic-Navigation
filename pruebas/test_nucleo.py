"""Propiedades basicas del nucleo."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from navegacion_adaptativa.mision import correr
from navegacion_adaptativa.nsga3 import das_dennis, frentes
from navegacion_adaptativa.nucleo import (NX, ROBOTS, ajustar, altura_primitiva, anillo, campo_suave,
                                          costo_total, disco, grad_nodo, pesos_metropolis, rho_celda, semilla)


def test_pendiente_y_escalon():
    ny = 40
    con = np.ones(NX * ny, np.int64)
    x = (np.repeat(np.arange(NX), ny) + .5) * .1
    rob = ROBOTS["ruedas"]
    out = np.zeros(3)
    rho_celda(x * np.tan(np.radians(10)), con, NX, ny, 100, 20, disco(rob[0]), rob, out)
    assert abs(np.degrees(out[1]) - 10) < 1e-3 and out[0] < 1e-9
    r = rho_celda(np.where(x > 10, 0.30, 0.0), con, NX, ny, 100, 20, disco(rob[0]), rob, out)
    assert r > 1


def test_metropolis_doblemente_estocastica():
    W = pesos_metropolis(anillo(7), 7)
    assert np.allclose(W.sum(0), 1) and np.allclose(W.sum(1), 1) and (W >= 0).all()


def test_gradiente_analitico():
    ny, K, m = 40, 8, 4
    rng = np.random.default_rng(0)
    F = campo_suave(1 + 4 * rng.random(NX * ny), NX, ny, 0, NX)
    X = np.stack([np.linspace(5, 8, K), 2 + .3 * rng.random(K)], 1).ravel()
    cen, anc = 5 + (np.arange(m) + .5) * 3 / m, .5
    G = np.zeros(2 * K)
    for r in range(m):
        g = np.zeros(2 * K)
        grad_nodo(X, K, F, NX, ny, r, m, cen, anc, g)
        G += g
    for d in range(2, 2 * K - 2):
        h = 1e-6
        a, b = X.copy(), X.copy()
        a[d] += h
        b[d] -= h
        num = (costo_total(a, K, F, NX, ny, m, cen, anc) - costo_total(b, K, F, NX, ny, m, cen, anc)) / (2 * h)
        assert abs(num - G[d]) < 1e-4 * max(1, abs(num))


def test_los_tres_ajustes_recuperan_una_roca():
    v = np.array([5.0, 2.0, .5, .35, .6, .4, 2.0])
    q = np.arange(-.8, .81, .1)
    P = np.array([[5 + a, 2 + b, altura_primitiva(v, 5 + a, 2 + b)] for a in q for b in q])
    lo = np.array([4.6, 1.6, .08, .08, 0, .24, 2.0])
    hi = np.array([5.4, 2.4, .9, .9, np.pi, .52, 8.0])
    for met in range(3):
        _, f = ajustar(P, len(P), lo, hi, .2, 30, 60, met, semilla(3))
        assert f < 0.03


def test_nsga3_piezas():
    assert len(das_dennis(3, 4)) == 15
    F = np.array([[1, 2], [2, 1], [2, 2], [3, 3]], float)
    assert [sorted(f.tolist()) for f in frentes(F)] == [[0, 1], [2], [3]]


def test_mision_reproducible():
    a, b = (correr("montana", .5, "orugas", "adaptativa", 9) for _ in range(2))
    assert np.array_equal(a, b)
