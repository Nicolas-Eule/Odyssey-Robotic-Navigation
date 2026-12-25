"""Compara las politicas de computo en un terreno.

    python ejemplo.py --escena montana --dificultad 45 --robot ruedas --semilla 3
"""
import argparse

from navegacion_adaptativa.mision import POLITICAS, correr
from navegacion_adaptativa.nucleo import ESCENAS, RESULTADOS, ROBOTS

a = argparse.ArgumentParser()
a.add_argument("--escena", choices=list(ESCENAS), default="montana")
a.add_argument("--dificultad", type=float, default=45, help="0 a 100")
a.add_argument("--robot", choices=list(ROBOTS), default="ruedas")
a.add_argument("--semilla", type=int, default=3)
a.add_argument("--sensor", choices=["lidar", "estereo"], default="lidar")
o = a.parse_args()
print("{:<12}{:>10}{:>12}{:>12}{:>10}".format("politica", "resultado", "distancia", "tiempo s", "Mop"))
for p in POLITICAS:
    r = correr(o.escena, o.dificultad / 100, o.robot, p, o.semilla, sensor=["lidar", "estereo"].index(o.sensor))
    print("{:<12}{:>10}{:>12.1f}{:>12.1f}{:>10.0f}".format(p, RESULTADOS[int(r[0])], r[1], r[2], r[3] / 1e6))
