#!/usr/bin/env python3
"""
point_optimizer.py
Modulo de optimizacion multi-objetivo para pipeline de nubes de puntos.
Basado en los fundamentos del curso de Vision de Maquina (UNAL).

Tema 5 - Redes neuronales: optimizacion, gradient descent, hiperparametros.
Tema 10 - Reduccion de dimensionalidad como optimizacion de representacion.

Algoritmos: NSGA-II, NSGA-III, PSO, Busqueda Bayesiana.

NOTA SOBRE LA METRICA DE OPTIMIZACION:
La metrica utilizada ("indice_calidad") NO es el F1-score estandar de
clasificacion. Es un indice custom que combina:
  - purity: ratio de separacion inter-cluster vs intra-cluster
    (puede exceder 1.0, se trunca en 10.0)
  - compresion: proporcion de puntos eliminados tras filtrado
  - indice_calidad: media armonica de purity y (1 - compresion)
    Puede exceder 1.0 cuando purity > 1.0. Rango practico: [0, ~2.0]
"""
import time
from copy import deepcopy

import numpy as np
from scipy.spatial import cKDTree


def rangos_adaptativos(puntos):
    """Rangos de busqueda expresados en la escala de cada nube.

    Con rangos absolutos (p. ej. z_min en [0.01, 0.3] m) una nube centrada en el
    origen o en otras unidades pierde todos sus puntos en el recorte y el indice
    vale 0 para cualquier configuracion. Aqui el voxel y la tolerancia son
    multiplos de la distancia media al vecino (d0) y el recorte en z se limita a
    las colas de la distribucion.
    """
    p = np.asarray(puntos)[:, :3]
    d0 = float(np.median(cKDTree(p).query(p, k=2)[0][:, 1]))
    z0, z1 = np.percentile(p[:, 2], [0, 100])
    dz = max(z1 - z0, 1e-6)
    return {
        "voxel_size": (0.8 * d0, 4.0 * d0),
        "z_min": (z0 - 0.01 * dz, z0 + 0.10 * dz),
        "z_max": (z1 - 0.10 * dz, z1 + 0.01 * dz),
        "std_ratio": (1.0, 4.0),
        "k_sor": (5, 40),
        "tolerancia": (2.0 * d0, 10.0 * d0),
        "min_puntos": (10, 100),
    }


class PipelineEvaluador:
    """Evalua un pipeline completo de filtrado + segmentacion con metricas."""

    def __init__(self):
        pass

    def evaluar(self, puntos, parametros):
        from point_filters import FiltroVoxelGrid, FiltroEstadisticoOutlier, FiltroRangoProfundidad
        from point_segmentation import ClusteringEuclidiano

        t0 = time.time()

        if not isinstance(puntos, np.ndarray) or puntos.ndim != 2 or puntos.shape[1] < 3:
            return {"f1_score": 0.0, "purity": 0.0, "tiempo": time.time() - t0,
                    "compresion": 1.0, "n_objetos": 0}

        if not isinstance(parametros, dict):
            return {"f1_score": 0.0, "purity": 0.0, "tiempo": time.time() - t0,
                    "compresion": 1.0, "n_objetos": 0}

        if len(puntos) < 10:
            return {"f1_score": 0.0, "purity": 0.0, "tiempo": time.time() - t0,
                    "compresion": 1.0, "n_objetos": 0}

        p = puntos.copy()

        try:
            filtro_v = FiltroVoxelGrid(voxel_size=parametros.get("voxel_size", 0.01))
            p = filtro_v.aplicar(p)
            filtro_r = FiltroRangoProfundidad(
                z_min=parametros.get("z_min", 0.1),
                z_max=parametros.get("z_max", 3.0))
            p = filtro_r.aplicar(p)
            filtro_s = FiltroEstadisticoOutlier(
                k_vecinos=int(parametros.get("k_sor", 20)),
                std_ratio=parametros.get("std_ratio", 2.0))
            p = filtro_s.aplicar(p)
        except Exception as e:
            import sys
            print("[PipelineEvaluador] Error en filtrado: {}".format(e), file=sys.stderr)

        if len(p) < 10:
            return {"f1_score": 0.0, "purity": 0.0, "tiempo": time.time() - t0,
                    "compresion": 1.0, "n_objetos": 0}

        seg = ClusteringEuclidiano(
            tolerancia=parametros.get("tolerancia", 0.02),
            min_puntos=int(parametros.get("min_puntos", 20)))
        clusters = seg.segmentar(p)
        n_obj = len(clusters)

        compresion = 1.0 - (len(p) / len(puntos)) if len(puntos) > 0 else 0.0

        purity = 0.0
        if n_obj > 0:
            centroides = [c[:, :3].mean(axis=0) for c in clusters]
            dists_inter = []
            for i in range(len(centroides)):
                for j in range(i + 1, len(centroides)):
                    dists_inter.append(np.linalg.norm(centroides[i] - centroides[j]))
            dists_intra = [np.max(np.linalg.norm(c[:, :3] - c[:, :3].mean(axis=0), axis=1)) for c in clusters]
            sep = np.mean(dists_inter) if dists_inter else 0
            comp = np.mean(dists_intra) if dists_intra else 1
            purity = min(sep / (comp + 1e-10), 10.0)

        f1 = (2 * purity * (1 - compresion)) / (purity + (1 - compresion) + 1e-10)

        return {
            "f1_score": f1,
            "purity": purity,
            "compresion": compresion,
            "n_objetos": n_obj,
            "tiempo": time.time() - t0,
        }


class NSGA2:
    """
    NSGA-II: Non-dominated Sorting Genetic Algorithm II.

    CONCEPTO DEL CURSO (Tema 5 - Optimizacion, hiperparametros):
    Algoritmo evolutivo multi-objetivo. Cada cromosoma = conjunto de
    hiperparametros del pipeline. Frontera de Pareto = mejores trade-offs.
    Crowding distance = diversidad en la frontera.

    Relacion con optimizacion de hiperparametros en redes neuronales (Tema 5).
    """

    def __init__(self, n_poblacion=20, n_generaciones=15, tasa_crossover=0.8, tasa_mutacion=0.15):
        self.n_poblacion = n_poblacion
        self.n_generaciones = n_generaciones
        self.tasa_crossover = tasa_crossover
        self.tasa_mutacion = tasa_mutacion
        self.evaluador = PipelineEvaluador()
        self.rangos = {
            "voxel_size": (0.003, 0.03),
            "z_min": (0.01, 0.3),
            "z_max": (1.0, 5.0),
            "std_ratio": (1.0, 4.0),
            "k_sor": (5, 40),
            "tolerancia": (0.005, 0.05),
            "min_puntos": (10, 100),
        }
        self.historial = []

    def _cromosoma_aleatorio(self):
        c = {}
        for k, (lo, hi) in self.rangos.items():
            c[k] = np.random.uniform(lo, hi)
        c["min_puntos"] = int(c["min_puntos"])
        c["k_sor"] = int(c["k_sor"])
        return c

    def _domina(self, m1, m2):
        mejor = False
        for k in ["f1_score", "purity"]:
            if m1[k] > m2[k]: mejor = True
            elif m1[k] < m2[k]: return False
        if m1["tiempo"] < m2["tiempo"]: mejor = True
        elif m1["tiempo"] > m2["tiempo"]: return False
        return mejor

    def _sort_dominancia(self, metricas):
        n = len(metricas)
        dom = [[] for _ in range(n)]
        count = np.zeros(n, dtype=int)
        for i in range(n):
            for j in range(i + 1, n):
                if self._domina(metricas[i], metricas[j]):
                    dom[i].append(j); count[j] += 1
                elif self._domina(metricas[j], metricas[i]):
                    dom[j].append(i); count[i] += 1
        rangos = np.full(n, -1, dtype=int)
        r, frontal = 0, np.where(count == 0)[0].tolist()
        while frontal:
            siguiente = []
            for i in frontal:
                rangos[i] = r
                for j in dom[i]:
                    count[j] -= 1
                    if count[j] == 0: siguiente.append(j)
            frontal = siguiente; r += 1
        return rangos

    def _crowding(self, metricas, indices):
        if len(indices) <= 2:
            return {i: float('inf') for i in indices}
        dist = {i: 0.0 for i in indices}
        for obj in ["f1_score", "purity", "tiempo"]:
            vals = sorted([(metricas[i][obj], i) for i in indices])
            dist[vals[0][1]] = dist[vals[-1][1]] = float('inf')
            rango = vals[-1][0] - vals[0][0]
            if rango < 1e-10: continue
            for k in range(1, len(vals) - 1):
                dist[vals[k][1]] += (vals[k+1][0] - vals[k-1][0]) / rango
        return dist

    def optimizar(self, puntos):
        print("=== NSGA-II: Iniciando optimizacion ===")
        self.rangos = rangos_adaptativos(puntos)
        poblacion = [self._cromosoma_aleatorio() for _ in range(self.n_poblacion)]

        for gen in range(self.n_generaciones):
            t0 = time.time()
            metricas = [self.evaluador.evaluar(puntos, p) for p in poblacion]
            rangos = self._sort_dominancia(metricas)

            fronts = {}
            for i, r in enumerate(rangos):
                fronts.setdefault(r, []).append(i)
            cd_total = {}
            for r, idxs in fronts.items():
                cd_total.update(self._crowding(metricas, idxs))

            ics = [m["f1_score"] for m in metricas]
            self.historial.append({
                "gen": gen, "mejor_ic": max(ics), "prom_ic": np.mean(ics),
                "tiempo": time.time() - t0
            })

            elite_idx = sorted(range(len(poblacion)), key=lambda i: (rangos[i], -cd_total.get(i, 0)))[:self.n_poblacion // 3]
            nueva = [deepcopy(poblacion[i]) for i in elite_idx]

            while len(nueva) < self.n_poblacion:
                i, j = np.random.choice(len(poblacion), 2, replace=False)
                p1 = poblacion[i] if rangos[i] < rangos[j] or (rangos[i] == rangos[j] and cd_total.get(i, 0) >= cd_total.get(j, 0)) else poblacion[j]
                i2, j2 = np.random.choice(len(poblacion), 2, replace=False)
                p2 = poblacion[i2] if rangos[i2] < rangos[j2] or (rangos[i2] == rangos[j2] and cd_total.get(i2, 0) >= cd_total.get(j2, 0)) else poblacion[j2]

                hijo = deepcopy(p1)
                if np.random.random() < self.tasa_crossover:      # cruce uniforme
                    for k in self.rangos:
                        if np.random.random() < 0.5:
                            hijo[k] = p2[k]
                for k in self.rangos:
                    if np.random.random() < self.tasa_mutacion:
                        lo, hi = self.rangos[k]
                        hijo[k] = np.clip(hijo[k] + np.random.normal(0, (hi - lo) * 0.1), lo, hi)
                hijo["min_puntos"] = int(hijo["min_puntos"])
                hijo["k_sor"] = int(hijo["k_sor"])
                nueva.append(hijo)

            poblacion = nueva

            if gen % 3 == 0 or gen == self.n_generaciones - 1:
                print("  Gen {:2d} | IC mejor: {:.4f} | Prom: {:.4f}".format(
                    gen + 1, self.historial[-1]["mejor_ic"], self.historial[-1]["prom_ic"]))

        metricas_finales = [self.evaluador.evaluar(puntos, p) for p in poblacion]
        mejor_idx = max(range(len(metricas_finales)), key=lambda i: metricas_finales[i]["f1_score"])

        print("=== NSGA-II completado ===")
        print("Mejor IC: {:.4f}".format(metricas_finales[mejor_idx]["f1_score"]))

        return {
            "mejor_solucion": poblacion[mejor_idx],
            "mejor_metrica": metricas_finales[mejor_idx],
            "historial": self.historial,
        }


class NSGA3:
    """
    NSGA-III: Non-dominated Sorting Genetic Algorithm III.

    CONCEPTO DEL CURSO (Tema 5 - Optimizacion multi-objetivo):
    Extension de NSGA-II para problemas con mas de 3 objetivos.
    Usa direcciones de referencia (Das-Dennis) en vez de crowding distance
    para mantener diversidad en el frente de Pareto.

    Implementacion simplificada con 3 objetivos: indice_calidad, purity, tiempo.
    """

    def __init__(self, n_poblacion=20, n_generaciones=15, tasa_mutacion=0.15, tasa_crossover=0.8):
        self.n_poblacion = n_poblacion
        self.n_generaciones = n_generaciones
        self.tasa_mutacion = tasa_mutacion
        self.tasa_crossover = tasa_crossover
        self.evaluador = PipelineEvaluador()
        self.rangos = {
            "voxel_size": (0.003, 0.03),
            "z_min": (0.01, 0.3),
            "z_max": (1.0, 5.0),
            "std_ratio": (1.0, 4.0),
            "k_sor": (5, 40),
            "tolerancia": (0.005, 0.05),
            "min_puntos": (10, 100),
        }
        self.n_objetivos = 3
        self.historial = []
        self._ref_dirs = self._generar_das_dennis(self.n_objetivos, 12)

    def _generar_das_dennis(self, n_obj, n_div):
        """Genera direcciones de referencia uniformes (Das-Dennis)."""
        refs = []
        for i in range(n_div + 1):
            for j in range(n_div + 1 - i):
                k = n_div - i - j
                ref = np.array([i, j, k], dtype=float) / n_div
                refs.append(ref)
        return np.array(refs)

    def _cromosoma_aleatorio(self):
        c = {}
        for k, (lo, hi) in self.rangos.items():
            c[k] = np.random.uniform(lo, hi)
        c["min_puntos"] = int(c["min_puntos"])
        c["k_sor"] = int(c["k_sor"])
        return c

    def _a_objetivos(self, metrica):
        """Convierte metrica a vector de objetivos (minimizar todos)."""
        return np.array([
            -metrica["f1_score"],
            -metrica["purity"],
            metrica["tiempo"],
        ])

    def _asociar_ref(self, objs, ideal_point, ref_dirs):
        """Asocia cada solucion a la direccion de referencia mas cercana."""
        norm_objs = objs - ideal_point
        norm_objs = np.maximum(norm_objs, 1e-10)
        norm_objs = norm_objs / (np.linalg.norm(norm_objs, axis=1, keepdims=True) + 1e-10)

        asociaciones = []
        for i in range(len(objs)):
            dists = np.linalg.norm(ref_dirs - norm_objs[i:i+1], axis=1)
            asociaciones.append(np.argmin(dists))
        return np.array(asociaciones)

    def _sort_dominancia(self, metricas):
        n = len(metricas)
        dom = [[] for _ in range(n)]
        count = np.zeros(n, dtype=int)
        for i in range(n):
            for j in range(i + 1, n):
                o1 = self._a_objetivos(metricas[i])
                o2 = self._a_objetivos(metricas[j])
                d12 = np.all(o1 <= o2) and np.any(o1 < o2)
                d21 = np.all(o2 <= o1) and np.any(o2 < o1)
                if d12:
                    dom[i].append(j); count[j] += 1
                elif d21:
                    dom[j].append(i); count[i] += 1
        rangos = np.full(n, -1, dtype=int)
        r, frontal = 0, np.where(count == 0)[0].tolist()
        while frontal:
            siguiente = []
            for i in frontal:
                rangos[i] = r
                for j in dom[i]:
                    count[j] -= 1
                    if count[j] == 0: siguiente.append(j)
            frontal = siguiente; r += 1
        return rangos

    def optimizar(self, puntos):
        print("=== NSGA-III: Iniciando optimizacion ===")
        self.rangos = rangos_adaptativos(puntos)
        poblacion = [self._cromosoma_aleatorio() for _ in range(self.n_poblacion)]

        for gen in range(self.n_generaciones):
            t0 = time.time()
            metricas = [self.evaluador.evaluar(puntos, p) for p in poblacion]
            rangos = self._sort_dominancia(metricas)

            fronts = {}
            for i, r in enumerate(rangos):
                fronts.setdefault(r, []).append(i)

            objs_todos = np.array([self._a_objetivos(m) for m in metricas])
            ideal_point = np.min(objs_todos, axis=0)

            asociaciones = self._asociar_ref(objs_todos, ideal_point, self._ref_dirs)

            crowding_niche = np.zeros(len(poblacion))
            for niche_id in range(len(self._ref_dirs)):
                miembros = np.where(asociaciones == niche_id)[0]
                if len(miembros) == 0:
                    continue
                if len(miembros) == 1:
                    crowding_niche[miembros[0]] = float('inf')
                else:
                    objs_nicho = objs_todos[miembros]
                    dists = np.linalg.norm(objs_nicho - ideal_point, axis=1)
                    orden = np.argsort(dists)
                    crowding_niche[miembros[orden[0]]] = float('inf')
                    crowding_niche[miembros[orden[-1]]] = float('inf')

            ics = [m["f1_score"] for m in metricas]
            self.historial.append({
                "gen": gen, "mejor_ic": max(ics), "prom_ic": np.mean(ics),
                "tiempo": time.time() - t0
            })

            elite_idx = sorted(range(len(poblacion)),
                               key=lambda i: (rangos[i], -crowding_niche[i]))[:self.n_poblacion // 3]
            nueva = [deepcopy(poblacion[i]) for i in elite_idx]

            while len(nueva) < self.n_poblacion:
                i, j = np.random.choice(len(poblacion), 2, replace=False)
                p1 = poblacion[i] if rangos[i] < rangos[j] or (rangos[i] == rangos[j] and crowding_niche[i] >= crowding_niche[j]) else poblacion[j]
                i2, j2 = np.random.choice(len(poblacion), 2, replace=False)
                p2 = poblacion[i2] if rangos[i2] < rangos[j2] or (rangos[i2] == rangos[j2] and crowding_niche[i2] >= crowding_niche[j2]) else poblacion[j2]

                hijo = deepcopy(p1)
                if np.random.random() < self.tasa_crossover:      # cruce uniforme
                    for k in self.rangos:
                        if np.random.random() < 0.5:
                            hijo[k] = p2[k]
                for k in self.rangos:
                    if np.random.random() < self.tasa_mutacion:
                        lo, hi = self.rangos[k]
                        hijo[k] = np.clip(hijo[k] + np.random.normal(0, (hi - lo) * 0.1), lo, hi)
                hijo["min_puntos"] = int(hijo["min_puntos"])
                hijo["k_sor"] = int(hijo["k_sor"])
                nueva.append(hijo)

            poblacion = nueva

            if gen % 3 == 0 or gen == self.n_generaciones - 1:
                print("  Gen {:2d} | IC mejor: {:.4f} | Prom: {:.4f}".format(
                    gen + 1, self.historial[-1]["mejor_ic"], self.historial[-1]["prom_ic"]))

        metricas_finales = [self.evaluador.evaluar(puntos, p) for p in poblacion]
        mejor_idx = max(range(len(metricas_finales)), key=lambda i: metricas_finales[i]["f1_score"])

        print("=== NSGA-III completado ===")
        print("Mejor IC: {:.4f}".format(metricas_finales[mejor_idx]["f1_score"]))

        return {
            "mejor_solucion": poblacion[mejor_idx],
            "mejor_metrica": metricas_finales[mejor_idx],
            "historial": self.historial,
        }


class PSO:
    """
    Particle Swarm Optimization.

    CONCEPTO DEL CURSO (Tema 5 - Optimizacion):
    Cada particula tiene posicion y velocidad. Actualiza segun pbest y gbest.
    Mas rapido que NSGA-II pero mono-objetivo.
    """

    def __init__(self, n_particulas=15, n_iteraciones=20, w=0.7, c1=1.5, c2=1.5):
        self.n_particulas = n_particulas
        self.n_iteraciones = n_iteraciones
        self.w, self.c1, self.c2 = w, c1, c2
        self.evaluador = PipelineEvaluador()
        self.rangos = {
            "voxel_size": (0.003, 0.03), "z_min": (0.01, 0.3), "z_max": (1.0, 5.0),
            "std_ratio": (1.0, 4.0), "k_sor": (5, 40), "tolerancia": (0.005, 0.05),
            "min_puntos": (10, 100),
        }
        self.historial = []

    def optimizar(self, puntos):
        print("=== PSO: Iniciando ===")
        self.rangos = rangos_adaptativos(puntos)
        particulas = []
        velocidades = []
        for _ in range(self.n_particulas):
            p, v = {}, {}
            for k, (lo, hi) in self.rangos.items():
                p[k] = np.random.uniform(lo, hi)
                v[k] = np.random.uniform(-(hi-lo)*0.1, (hi-lo)*0.1)
            p["min_puntos"] = int(p["min_puntos"])
            p["k_sor"] = int(p["k_sor"])
            particulas.append(p); velocidades.append(v)

        pbest = [deepcopy(p) for p in particulas]
        pbest_scores = [self.evaluador.evaluar(puntos, p)["f1_score"] for p in particulas]
        gbest = deepcopy(pbest[np.argmax(pbest_scores)])
        gbest_score = max(pbest_scores)

        for it in range(self.n_iteraciones):
            for i in range(self.n_particulas):
                score = self.evaluador.evaluar(puntos, particulas[i])["f1_score"]
                if score > pbest_scores[i]:
                    pbest[i] = deepcopy(particulas[i]); pbest_scores[i] = score
                if score > gbest_score:
                    gbest = deepcopy(particulas[i]); gbest_score = score

            for i in range(self.n_particulas):
                for k in self.rangos:
                    lo, hi = self.rangos[k]
                    r1, r2 = np.random.random(), np.random.random()
                    velocidades[i][k] = (self.w * velocidades[i][k] +
                        self.c1 * r1 * (pbest[i][k] - particulas[i][k]) +
                        self.c2 * r2 * (gbest[k] - particulas[i][k]))
                    particulas[i][k] = np.clip(particulas[i][k] + velocidades[i][k], lo, hi)
                particulas[i]["min_puntos"] = int(particulas[i]["min_puntos"])
                particulas[i]["k_sor"] = int(particulas[i]["k_sor"])

            self.historial.append({"iter": it, "mejor_ic": gbest_score, "prom_ic": np.mean(pbest_scores)})
            if it % 5 == 0:
                print("  Iter {:2d} | IC: {:.4f}".format(it + 1, gbest_score))

        print("=== PSO completado ===")
        return {"mejor_solucion": gbest, "mejor_score": gbest_score, "historial": self.historial}


class BusquedaBayesiana:
    """
    Busqueda secuencial basada en modelo (sustituto k-NN + mejora esperada).

    El sustituto es un promedio de los 5 vecinos evaluados mas cercanos, no un
    proceso gaussiano; se conserva el nombre de la clase por compatibilidad.

    CONCEPTO DEL CURSO (Tema 5 - Hiperparametros):
    Construye un modelo probabilistico de la funcion objetivo y lo usa
    para decidir que parametros evaluar, balanceando exploracion y explotacion.
    Funcion de adquisicion: Expected Improvement (EI).
    """

    def __init__(self, n_iteraciones=15, n_iniciales=5):
        self.n_iteraciones = n_iteraciones
        self.n_iniciales = n_iniciales
        self.evaluador = PipelineEvaluador()
        self.rangos = {
            "voxel_size": (0.003, 0.03), "z_min": (0.01, 0.3), "z_max": (1.0, 5.0),
            "std_ratio": (1.0, 4.0), "k_sor": (5, 40), "tolerancia": (0.005, 0.05),
            "min_puntos": (10, 100),
        }
        self.keys = list(self.rangos.keys())
        self.historial = []

    def _a_vec(self, c):
        return np.array([(c[k] - self.rangos[k][0]) / (self.rangos[k][1] - self.rangos[k][0]) for k in self.keys])

    def _de_vec(self, v):
        c = {}
        for i, k in enumerate(self.keys):
            lo, hi = self.rangos[k]
            c[k] = v[i] * (hi - lo) + lo
        c["min_puntos"] = int(c["min_puntos"])
        c["k_sor"] = int(c["k_sor"])
        return c

    def optimizar(self, puntos):
        print("=== Busqueda Bayesiana: Iniciando ===")
        self.rangos = rangos_adaptativos(puntos)
        obs_X, obs_y = [], []

        for _ in range(self.n_iniciales):
            c = {k: np.random.uniform(lo, hi) for k, (lo, hi) in self.rangos.items()}
            c["min_puntos"] = int(c["min_puntos"]); c["k_sor"] = int(c["k_sor"])
            score = self.evaluador.evaluar(puntos, c)["f1_score"]
            obs_X.append(self._a_vec(c)); obs_y.append(score)

        mejor_idx = np.argmax(obs_y)
        mejor_score = obs_y[mejor_idx]
        mejor_vec = deepcopy(obs_X[mejor_idx])

        for it in range(self.n_iteraciones):
            X_obs = np.array(obs_X); y_obs = np.array(obs_y)
            candidatos = np.random.uniform(0, 1, (500, len(self.keys)))
            vecinos = cKDTree(X_obs).query(candidatos, k=min(len(X_obs), 5))[1]
            mu = np.mean(y_obs[vecinos], axis=1)
            sigma = np.std(y_obs[vecinos], axis=1) + 1e-10
            from scipy.stats import norm
            Z = (mu - mejor_score - 0.01) / sigma
            ei = (mu - mejor_score - 0.01) * norm.cdf(Z) + sigma * norm.pdf(Z)
            mejor_cand = candidatos[np.argmax(ei)]
            c = self._de_vec(mejor_cand)
            score = self.evaluador.evaluar(puntos, c)["f1_score"]
            obs_X.append(mejor_cand); obs_y.append(score)
            if score > mejor_score:
                mejor_score = score; mejor_vec = deepcopy(mejor_cand)
            self.historial.append({"iter": it, "mejor_ic": mejor_score, "prom_ic": score})
            if it % 5 == 0:
                print("  Iter {:2d} | IC: {:.4f}".format(it + 1, mejor_score))

        print("=== Busqueda Bayesiana completada ===")
        return {"mejor_solucion": self._de_vec(mejor_vec), "mejor_score": mejor_score, "historial": self.historial}
