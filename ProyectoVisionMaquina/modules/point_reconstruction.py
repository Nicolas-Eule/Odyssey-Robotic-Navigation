#!/usr/bin/env python3
"""
point_reconstruction.py
Modulo de reconstruccion de superficies 3D a partir de nubes de puntos, y de
optimizacion multiobjetivo de los parametros de esa reconstruccion.

CONCEPTOS DEL CURSO (Vision de Maquina - UNAL):
Tema 2  - Adquisicion: la nube proviene de sensores laser o camaras de
          profundidad; la reconstruccion invierte el muestreo del sensor.
Tema 5  - Optimizacion de hiperparametros: los parametros de la reconstruccion
          (tamano de voxel, radio de normales, radios del Ball Pivoting) se
          buscan con NSGA-III en lugar de fijarse a mano.
Tema 11 - Caracteristicas locales: las normales por vecindad son el descriptor
          local que orienta la superficie.
Tema 12 - Segmentacion: la extraccion iterativa de planos (RANSAC) separa el
          fondo (piso, paredes) de los objetos, como sustraccion de fondo.

Funciones principales:
    extraer_planos_iterativo(puntos, ...)   -> (planos, restante)
    reconstruir_bpa(puntos, ...)            -> malla open3d (parametros adaptativos)
    EvaluadorReconstruccion                 -> metricas de calidad de una malla
    OptimizadorReconstruccionNSGA3          -> NSGA-III sobre los parametros
"""
import time

import numpy as np
from scipy.spatial import cKDTree

try:
    import open3d as o3d
    OPEN3D_OK = True
except ImportError:
    OPEN3D_OK = False


# ---------------------------------------------------------------------------
# Segmentacion del entorno: extraccion iterativa de planos (fondo)
# ---------------------------------------------------------------------------

def extraer_planos_iterativo(puntos, umbral_dist=0.03, max_planos=4,
                             fraccion_minima=0.12, iteraciones=300):
    """Extrae de forma iterativa los planos dominantes de una escena.

    En un escaneo indoor, el piso, las paredes y las superficies grandes
    conectan todos los objetos entre si: sin retirarlas, el clustering produce
    un unico grupo gigante. Este procedimiento aplica RANSAC repetidamente
    (segmentacion basada en modelo, Tema 12; sustraccion de fondo, Tema 14):
    ajusta un plano, lo retira, y repite mientras el plano hallado cubra al
    menos `fraccion_minima` de los puntos restantes.

    Devuelve (lista_de_planos, puntos_restantes) como arreglos numpy.
    """
    if not OPEN3D_OK:
        raise ImportError("extraer_planos_iterativo requiere open3d")

    nube = o3d.geometry.PointCloud()
    nube.points = o3d.utility.Vector3dVector(np.asarray(puntos)[:, :3])

    planos = []
    for _ in range(max_planos):
        if len(nube.points) < 500:
            break
        _, idx = nube.segment_plane(distance_threshold=umbral_dist,
                                    ransac_n=3, num_iterations=iteraciones)
        if len(idx) / len(nube.points) < fraccion_minima:
            break
        planos.append(np.asarray(nube.select_by_index(idx).points))
        nube = nube.select_by_index(idx, invert=True)

    return planos, np.asarray(nube.points)


# ---------------------------------------------------------------------------
# Reconstruccion de superficie con parametros adaptativos a la escala
# ---------------------------------------------------------------------------

def reconstruir_bpa(puntos, factor_voxel=1.2, factor_radio_normales=4.0,
                    radio_base=1.0, radio_mult=2.0, n_radios=4, k_orientacion=15):
    """Reconstruye una malla con Ball Pivoting, con parametros ADAPTATIVOS.

    Los parametros absolutos (por ejemplo voxel de 0.01 m) solo funcionan para
    nubes en metros; los modelos en otras unidades (milimetros, unidades CAD)
    los vuelven inutiles. Aqui todo se expresa como multiplos de la distancia
    media entre vecinos (d0), de modo que la reconstruccion funciona igual para
    el Bunny (metros), el Armadillo (unidades de escaner) o un mueble de la
    sala. Los factores son justamente los hiperparametros que el optimizador
    NSGA-III busca.

    Devuelve (malla, info) donde info es un diccionario con d0, tiempo y
    parametros efectivos.
    """
    if not OPEN3D_OK:
        raise ImportError("reconstruir_bpa requiere open3d")

    p = np.asarray(puntos)[:, :3]
    nube = o3d.geometry.PointCloud()
    nube.points = o3d.utility.Vector3dVector(p)

    # Escala caracteristica de la nube: distancia media al vecino mas cercano.
    d0 = float(np.mean(nube.compute_nearest_neighbor_distance()))

    t0 = time.time()
    # Homogeneizar densidad (filtro lineal de promediado, Tema 3).
    nube = nube.voxel_down_sample(voxel_size=factor_voxel * d0)
    d1 = float(np.mean(nube.compute_nearest_neighbor_distance()))

    # Normales por vecindad (caracteristica local, Tema 11) y orientacion
    # coherente, requisito del Ball Pivoting.
    nube.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=factor_radio_normales * d1, max_nn=30))
    nube.orient_normals_consistent_tangent_plane(k=int(k_orientacion))

    # Radios de la esfera pivotante en progresion geometrica sobre d1.
    radios = [radio_base * d1 * (radio_mult ** i) for i in range(int(n_radios))]
    malla = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        nube, o3d.utility.DoubleVector(radios))

    info = {
        "d0": d0, "d1": d1, "radios": radios,
        "n_puntos": len(nube.points),
        "n_vertices": len(malla.vertices),
        "n_triangulos": len(malla.triangles),
        "tiempo": time.time() - t0,
    }
    return malla, info


def malla_a_plotly(malla, max_triangulos=20000):
    """Prepara (vertices, caras) de una malla para graficar con Plotly.

    Si la malla es grande, se simplifica con decimacion cuadrica, que preserva
    la forma; esto sustituye el submuestreo manual de vertices, que descarta
    casi todas las caras al reindexar.
    """
    if len(malla.triangles) > max_triangulos:
        malla = malla.simplify_quadric_decimation(
            target_number_of_triangles=max_triangulos)
    return np.asarray(malla.vertices), np.asarray(malla.triangles)


# ---------------------------------------------------------------------------
# Evaluacion de la calidad de una reconstruccion (metricas, Temas 5 y 7)
# ---------------------------------------------------------------------------

class EvaluadorReconstruccion:
    """Evalua la calidad de la generacion del objeto 3D con tres criterios.

    Fidelidad: que tan cerca queda la superficie de los puntos medidos. Se
        muestrea la malla y se mide la distancia RMS de la nube original a la
        superficie, normalizada por la escala d0 de la nube.
    Integridad: fraccion de aristas interiores (una malla con muchos huecos
        tiene muchas aristas de frontera, que pertenecen a un solo triangulo).
    Costo: tiempo de reconstruccion mas un termino por tamano de la malla.

    La interfaz evaluar(puntos, parametros) y las claves del resultado son las
    mismas del PipelineEvaluador para poder reutilizar la maquinaria NSGA-III:
        f1_score  <- fidelidad   (maximizar)
        purity    <- integridad  (maximizar)
        tiempo    <- costo       (minimizar)
    """

    def evaluar(self, puntos, parametros):
        if not isinstance(puntos, np.ndarray) or puntos.ndim != 2:
            raise TypeError("evaluar(puntos, parametros): 'puntos' debe ser ndarray Nx3")
        if not isinstance(parametros, dict):
            raise TypeError("evaluar(puntos, parametros): 'parametros' debe ser dict")

        try:
            malla, info = reconstruir_bpa(
                puntos,
                factor_voxel=parametros.get("factor_voxel", 1.2),
                factor_radio_normales=parametros.get("factor_radio_normales", 4.0),
                radio_base=parametros.get("radio_base", 1.0),
                radio_mult=parametros.get("radio_mult", 2.0))
        except Exception as error:
            print("  [Aviso] Reconstruccion invalida penalizada: {}".format(error))
            return {"f1_score": 0.0, "purity": 0.0, "tiempo": 10.0,
                    "compresion": 1.0, "n_objetos": 0}

        n_tri = info["n_triangulos"]
        if n_tri < 10:
            return {"f1_score": 0.0, "purity": 0.0, "tiempo": info["tiempo"],
                    "compresion": 1.0, "n_objetos": 0}

        # Fidelidad: distancia RMS nube -> superficie, relativa a la escala d0.
        muestras = np.asarray(malla.sample_points_uniformly(
            number_of_points=min(4000, max(500, 2 * n_tri))).points)
        p = np.asarray(puntos)[:, :3]
        if len(p) > 4000:
            p = p[np.random.default_rng(0).choice(len(p), 4000, replace=False)]
        rms = float(np.sqrt(np.mean(cKDTree(muestras).query(p, k=1)[0] ** 2)))
        fidelidad = 1.0 / (1.0 + rms / max(info["d0"], 1e-9))

        # Integridad: 1 - fraccion de aristas de frontera.
        caras = np.asarray(malla.triangles)
        aristas = np.vstack([caras[:, [0, 1]], caras[:, [1, 2]], caras[:, [2, 0]]])
        aristas = np.sort(aristas, axis=1)
        _, conteos = np.unique(aristas, axis=0, return_counts=True)
        integridad = float((conteos >= 2).sum() / len(conteos))

        costo = info["tiempo"] + n_tri / 50000.0

        return {"f1_score": fidelidad, "purity": integridad, "tiempo": costo,
                "compresion": 0.0, "n_objetos": 1,
                "rms_relativo": rms / max(info["d0"], 1e-9),
                "n_triangulos": n_tri}


# ---------------------------------------------------------------------------
# NSGA-III para los parametros de la reconstruccion
# ---------------------------------------------------------------------------

class OptimizadorReconstruccionNSGA3:
    """NSGA-III compacto para la generacion optima del objeto 3D.

    Reutiliza el esquema de la clase NSGA3 del modulo point_optimizer
    (direcciones de referencia de Das-Dennis y seleccion por nichos), pero con
    el vector de decision de la reconstruccion y el EvaluadorReconstruccion.
    Objetivos: maximizar fidelidad, maximizar integridad, minimizar costo.
    """

    RANGOS = {
        "factor_voxel": (0.8, 3.0),
        "factor_radio_normales": (2.0, 8.0),
        "radio_base": (0.8, 2.0),
        "radio_mult": (1.4, 3.0),
    }

    def __init__(self, n_generaciones=6, n_particiones=4, tasa_mutacion=0.2, semilla=1):
        self.ref_dirs = self._das_dennis(n_particiones)
        self.n_poblacion = len(self.ref_dirs)
        self.n_generaciones = n_generaciones
        self.tasa_mutacion = tasa_mutacion
        self.evaluador = EvaluadorReconstruccion()
        self.rng = np.random.default_rng(semilla)
        self.historial = []

    @staticmethod
    def _das_dennis(p):
        """Direcciones de referencia uniformes sobre el simplex de 3 objetivos."""
        dirs = []
        for i in range(p + 1):
            for j in range(p + 1 - i):
                dirs.append([i / p, j / p, (p - i - j) / p])
        return np.array(dirs)

    def _niching(self, metricas, indices, n_faltan):
        """Seleccion por nichos: asocia soluciones a direcciones y elige de
        las menos pobladas (mecanismo de diversidad de NSGA-III)."""
        F = np.array([self._a_min(metricas[i]) for i in indices])
        ideal = F.min(axis=0)
        rango = F.max(axis=0) - ideal
        rango[rango < 1e-12] = 1.0
        Fn = (F - ideal) / rango
        normas = np.linalg.norm(self.ref_dirs, axis=1)
        proy = Fn @ self.ref_dirs.T / normas
        dist = np.sqrt(np.maximum((Fn ** 2).sum(axis=1, keepdims=True) - proy ** 2, 0.0))
        asociacion = dist.argmin(axis=1)
        dist_min = dist[np.arange(len(indices)), asociacion]
        elegidos, conteo = [], np.zeros(len(self.ref_dirs), dtype=int)
        disponibles = list(range(len(indices)))
        while len(elegidos) < n_faltan and disponibles:
            dirs_cand = set(asociacion[i] for i in disponibles)
            d = min(dirs_cand, key=lambda dd: conteo[dd])
            del_dir = [i for i in disponibles if asociacion[i] == d]
            sel = min(del_dir, key=lambda i: dist_min[i])
            elegidos.append(indices[sel])
            disponibles.remove(sel)
            conteo[d] += 1
        return elegidos

    @staticmethod
    def _a_min(m):
        return np.array([-m["f1_score"], -m["purity"], m["tiempo"]])

    def _aleatorio(self):
        return {k: float(self.rng.uniform(lo, hi)) for k, (lo, hi) in self.RANGOS.items()}

    def _domina(self, a, b):
        mejor = False
        for k, signo in [("f1_score", 1), ("purity", 1), ("tiempo", -1)]:
            if signo * a[k] > signo * b[k]:
                mejor = True
            elif signo * a[k] < signo * b[k]:
                return False
        return mejor

    def _frentes(self, metricas):
        n = len(metricas)
        conteo = np.zeros(n, dtype=int)
        dominados = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if self._domina(metricas[i], metricas[j]):
                    dominados[i].append(j); conteo[j] += 1
                elif self._domina(metricas[j], metricas[i]):
                    dominados[j].append(i); conteo[i] += 1
        rangos = np.full(n, -1, dtype=int)
        r, frente = 0, [i for i in range(n) if conteo[i] == 0]
        while frente:
            siguiente = []
            for i in frente:
                rangos[i] = r
                for j in dominados[i]:
                    conteo[j] -= 1
                    if conteo[j] == 0:
                        siguiente.append(j)
            frente, r = siguiente, r + 1
        return rangos

    def optimizar(self, puntos):
        print("=== NSGA-III (reconstruccion): {} direcciones, {} generaciones ===".format(
            self.n_poblacion, self.n_generaciones))
        poblacion = [self._aleatorio() for _ in range(self.n_poblacion)]

        for gen in range(self.n_generaciones):
            metricas = [self.evaluador.evaluar(puntos, c) for c in poblacion]
            rangos = self._frentes(metricas)
            f1s = [m["f1_score"] for m in metricas]
            self.historial.append({"gen": gen, "mejor_f1": max(f1s),
                                   "prom_f1": float(np.mean(f1s))})
            print("  Gen {:2d} | fidelidad mejor: {:.4f} | prom: {:.4f}".format(
                gen + 1, max(f1s), float(np.mean(f1s))))

            # Seleccion ambiental por frentes con nichos (mitad de la poblacion)
            objetivo = max(2, self.n_poblacion // 2)
            porfrente = {}
            for i, r in enumerate(rangos):
                porfrente.setdefault(r, []).append(i)
            padres = []
            for r in sorted(porfrente):
                if len(padres) + len(porfrente[r]) <= objetivo:
                    padres.extend(porfrente[r])
                else:
                    padres.extend(self._niching(
                        metricas, porfrente[r], objetivo - len(padres)))
                    break

            nueva = [dict(poblacion[i]) for i in padres]
            while len(nueva) < self.n_poblacion:
                a, b = self.rng.choice(len(padres), 2, replace=(len(padres) < 2))
                hijo = {}
                for k, (lo, hi) in self.RANGOS.items():
                    hijo[k] = poblacion[padres[a]][k] if self.rng.random() < 0.5 \
                        else poblacion[padres[b]][k]
                    if self.rng.random() < self.tasa_mutacion:
                        hijo[k] = float(np.clip(
                            hijo[k] + self.rng.normal(0, (hi - lo) * 0.12), lo, hi))
                nueva.append(hijo)
            poblacion = nueva

        metricas = [self.evaluador.evaluar(puntos, c) for c in poblacion]
        rangos = self._frentes(metricas)
        frente = [i for i, r in enumerate(rangos) if r == 0]
        mejor = max(frente, key=lambda i: metricas[i]["f1_score"])
        print("=== Completado. Frente: {} soluciones | fidelidad {:.4f} | "
              "integridad {:.4f} ===".format(
                  len(frente), metricas[mejor]["f1_score"], metricas[mejor]["purity"]))
        return {
            "mejor_solucion": poblacion[mejor],
            "mejor_metrica": metricas[mejor],
            "frente_pareto": [{"parametros": poblacion[i], "metricas": metricas[i]}
                              for i in frente],
            "historial": self.historial,
        }
