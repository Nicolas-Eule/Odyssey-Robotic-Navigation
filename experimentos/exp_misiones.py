"""
Experimento C - Misiones completas.

C1. Politicas de percepcion (C0..C4, adaptativa, costmap 2D, oraculo).
C2. Ablaciones y variantes sobre la politica adaptativa.
Semillas 1000 en adelante: ninguna se uso para ajustar el algoritmo (0-99).
Todas las comparaciones son pareadas: mismo terreno para todas las variantes.
"""
import csv
import itertools
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from navegacion_adaptativa.mision import POLITICAS, correr
from navegacion_adaptativa.nucleo import ESCENAS, RESULTADOS, ROBOTS

SAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "resultados")
DIF = (0.25, 0.5, 0.75, 1.0)
CAB = ["escena", "dificultad", "robot", "semilla", "variante", "resultado", "distancia_m", "tiempo_s",
       "operaciones", "ciclos", "rho_max", "escalares", "u0", "u1", "u2", "u3", "u4", "ms_cpu"]

VAR = {
    "adaptativa": {}, "sin_muestreo_dirigido": dict(dirigido=False),
    "sin_primitivas": dict(usa_rec=False), "sin_mecanismo": dict(mecanismo=False),
    "recon_ED": dict(reconstruccion=1), "recon_PSO": dict(reconstruccion=2),
    "estereo": dict(sensor=1),
    "tray_astar": dict(trayectoria=0), "tray_consenso": dict(trayectoria=1),
    "tray_dgd": dict(trayectoria=2), "tray_diging": dict(trayectoria=3),
    "tray_extra": dict(trayectoria=4), "tray_mppi": dict(trayectoria=6),
    "C4_sin_primitivas": dict(politica=4, usa_rec=False),
    "C3_sin_primitivas": dict(politica=3, usa_rec=False),
    "C2_sin_primitivas": dict(politica=2, usa_rec=False),
}


def una(a):
    e, d, rb, s, nom, kw = a
    kw = dict(kw)
    pol = kw.pop("politica", 5)
    t = time.perf_counter()
    r = correr(e, d, rb, pol, s, **kw)
    ms = 1e3 * (time.perf_counter() - t)
    return [e, d, rb, s, nom, RESULTADOS[int(r[0])], round(r[1], 3), round(r[2], 3), int(r[3]),
            int(r[5]), round(r[6], 3), int(r[7])] + [int(v) for v in r[8:]] + [round(ms, 2)]


def lanzar(trabajos, archivo):
    correr("hospital", 0.2, "ruedas", 5, 1)
    t = time.time()
    with Pool(os.cpu_count()) as P:
        R = P.map(una, trabajos, chunksize=32)
    with open(os.path.join(SAL, archivo), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CAB)
        w.writerows(R)
    print(archivo, len(R), "misiones en %.0f s" % (time.time() - t), flush=True)


if __name__ == "__main__":
    n1 = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    n2 = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    base = lambda n: itertools.product(ESCENAS, DIF, ROBOTS, range(1000, 1000 + n))
    lanzar([(e, d, r, s, p, dict(politica=i)) for e, d, r, s in base(n1)
            for i, p in enumerate(POLITICAS)], "c1_politicas.csv")
    lanzar([(e, d, r, s, v, kw) for e, d, r, s in base(n2) for v, kw in VAR.items()], "c2_variantes.csv")
