#!/usr/bin/env python3
"""
point_segmentation.py
Modulo de segmentacion de nubes de puntos 3D.
Basado en los fundamentos del curso de Vision de Maquina (UNAL).

Tema 11 - Caracteristicas locales y emparejamiento: RANSAC.
Tema 12 - Segmentacion de imagenes: clustering, region growing, watershed.
Tema 13 - Deteccion y segmentacion profunda.

Incluye: RANSAC, Region Growing, Clustering Euclidiano, DBSCAN, Curvatura.
"""
import time
from abc import ABC, abstractmethod

import numpy as np
from scipy.spatial import cKDTree


class SegmentadorNube(ABC):
    def __init__(self, nombre, concepto_curso):
        self.nombre = nombre
        self.concepto_curso = concepto_curso
        self.metricas = {}

    @abstractmethod
    def segmentar(self, puntos):
        pass


class SegmentadorRANSAC(SegmentadorNube):
    """
    RANSAC para deteccion de planos.

    CONCEPTO DEL CURSO (Tema 11 - Matching y RANSAC):
    Random Sample Consensus: selecciona N puntos aleatorios, ajusta un modelo
    (plano ax+by+cz+d=0), cuenta inliers, repite K veces. Robusto ante
    hasta 50% de outliers. Fundamental para matching geometrico.

    Aplicacion en nubes: detectar planos (pisos, mesas, paredes).
    """

    def __init__(self, max_distancia=0.02, max_iteraciones=1000):
        super().__init__(
            "RANSAC Planos",
            "Tema 11: Matching y RANSAC - estimacion robusta de modelos parametricos"
        )
        self.max_distancia = max_distancia
        self.max_iteraciones = max_iteraciones

    def _ajustar_plano(self, puntos_muestra):
        p1, p2, p3 = puntos_muestra[:3]
        v1, v2 = p2 - p1, p3 - p1
        normal = np.cross(v1, v2)
        norma = np.linalg.norm(normal)
        if norma < 1e-10:
            return None, None
        normal /= norma
        d = -np.dot(normal, p1)
        return normal, d

    def segmentar(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3]
        n = len(coords)
        mejor_inliers = 0
        mejor_normal = None
        mejor_d = None

        for _ in range(self.max_iteraciones):
            indices = np.random.choice(n, 3, replace=False)
            normal, d = self._ajustar_plano(coords[indices])
            if normal is None:
                continue
            distancias = np.abs(np.dot(coords, normal) + d)
            n_inliers = np.sum(distancias < self.max_distancia)
            if n_inliers > mejor_inliers:
                mejor_inliers = n_inliers
                mejor_normal, mejor_d = normal, d

        clusters = []
        if mejor_normal is not None:
            distancias = np.abs(np.dot(coords, mejor_normal) + mejor_d)
            plano = distancias < self.max_distancia
            resto = ~plano
            if np.sum(plano) >= 3:
                clusters.append(puntos[plano])
            if np.sum(resto) >= 3:
                clusters.append(puntos[resto])

        self.metricas = {
            "tiempo_s": time.time() - t0,
            "planos": 1 if mejor_normal is not None else 0,
            "inliers": mejor_inliers,
            "ratio_inliers": mejor_inliers / n if n > 0 else 0,
            "n_clusters": len(clusters),
        }
        return clusters


class SegmentadorCrecimientoRegiones(SegmentadorNube):
    """
    Region Growing Segmentation.

    CONCEPTO DEL CURSO (Tema 12 - Segmentacion basada en regiones):
    Parte de semillas y expande recursivamente si los vecinos tienen
    normales similares (angulo < umbral) y curvatura baja.
    Equivalente a flood fill en imagenes 2D.
    """

    def __init__(self, k_vecinos=16, angulo_umbral=25.0, curvatura_umbral=0.05):
        super().__init__(
            "Crecimiento de Regiones",
            "Tema 12: Segmentacion basada en regiones - expansion semilla en 3D"
        )
        self.k_vecinos = k_vecinos
        self.angulo_umbral = np.radians(angulo_umbral)
        self.curvatura_umbral = curvatura_umbral

    def _calcular_normales_y_curvatura(self, coords):
        arbol = cKDTree(coords)
        _, indices = arbol.query(coords, k=self.k_vecinos + 1)
        n = len(coords)
        normales = np.zeros((n, 3))
        curvaturas = np.zeros(n)

        for i in range(n):
            vecinos = coords[indices[i, 1:]]
            centroid = vecinos.mean(axis=0)
            cov = np.cov((vecinos - centroid).T)
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            orden = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[orden]
            eigenvectors = eigenvectors[:, orden]
            normales[i] = eigenvectors[:, 2]
            suma = eigenvalues.sum()
            curvaturas[i] = eigenvalues[0] / suma if suma > 1e-10 else 0.0

        return normales, curvaturas, arbol, indices

    def segmentar(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3]
        n = len(coords)
        normales, curvaturas, _, indices = self._calcular_normales_y_curvatura(coords)

        visitado = np.zeros(n, dtype=bool)
        semillas = np.argsort(curvaturas)[:max(1, n // 20)]
        clusters = []

        for semilla in semillas:
            if visitado[semilla]:
                continue
            cluster_indices = []
            cola = [semilla]
            while cola:
                idx = cola.pop(0)
                if visitado[idx]:
                    continue
                visitado[idx] = True
                cluster_indices.append(idx)
                for j in indices[idx, 1:]:
                    if visitado[j]:
                        continue
                    cos_ang = min(np.abs(np.dot(normales[idx], normales[j])), 1.0)
                    if np.arccos(cos_ang) < self.angulo_umbral and curvaturas[j] < self.curvatura_umbral:
                        cola.append(j)

            if len(cluster_indices) >= 10:
                clusters.append(puntos[cluster_indices])

        self.metricas = {
            "tiempo_s": time.time() - t0,
            "n_clusters": len(clusters),
            "puntos_segmentados": sum(len(c) for c in clusters),
        }
        return clusters


class ClusteringEuclidiano(SegmentadorNube):
    """
    Euclidean Clustering (conectividad por distancia).

    CONCEPTO DEL CURSO (Tema 12 - Clustering, K-means):
    Similar a clustering por conectividad: agrupa puntos dentro de un radio T
    y expande recursivamente. Equivalente a componentes conectadas en 2D.
    """

    def __init__(self, tolerancia=0.02, min_puntos=50, max_puntos=100000):
        super().__init__(
            "Clustering Euclidiano",
            "Tema 12: Clustering - segmentacion por conectividad en 3D"
        )
        self.tolerancia = tolerancia
        self.min_puntos = min_puntos
        self.max_puntos = max_puntos

    def segmentar(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3]
        n = len(coords)
        arbol = cKDTree(coords)
        visitado = np.zeros(n, dtype=bool)
        clusters = []

        for i in range(n):
            if visitado[i]:
                continue
            cluster_indices = []
            cola = [i]
            while cola:
                idx = cola.pop(0)
                if visitado[idx]:
                    continue
                visitado[idx] = True
                cluster_indices.append(idx)
                for j in arbol.query_ball_point(coords[idx], self.tolerancia):
                    if not visitado[j]:
                        cola.append(j)

            if self.min_puntos <= len(cluster_indices) <= self.max_puntos:
                clusters.append(puntos[cluster_indices])

        clusters.sort(key=lambda c: len(c), reverse=True)
        self.metricas = {
            "tiempo_s": time.time() - t0,
            "n_clusters": len(clusters),
            "tamanios": [len(c) for c in clusters],
        }
        return clusters


class SegmentadorDBSCAN(SegmentadorNube):
    """
    DBSCAN 3D.

    CONCEPTO DEL CURSO (Tema 12 - Clustering basado en densidad):
    Density-Based Spatial Clustering. Core points (>=MinPts vecinos en radio eps),
    Border points, Noise points. Detecta clusters de forma arbitraria
    y automaticamente identifica ruido.
    """

    def __init__(self, eps=0.03, min_samples=10):
        super().__init__(
            "DBSCAN 3D",
            "Tema 12: Clustering basado en densidad - forma arbitraria"
        )
        self.eps = eps
        self.min_samples = min_samples

    def segmentar(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3]
        n = len(coords)
        arbol = cKDTree(coords)
        vecinos = arbol.query_ball_point(coords, self.eps)
        etiqueta = np.full(n, -1, dtype=np.int32)
        cluster_id = 0

        for i in range(n):
            if etiqueta[i] != -1 or len(vecinos[i]) < self.min_samples:
                continue
            etiqueta[i] = cluster_id
            cola = list(vecinos[i])
            visitado_local = set(vecinos[i])
            while cola:
                idx = cola.pop(0)
                if etiqueta[idx] == -1:
                    etiqueta[idx] = cluster_id
                if len(vecinos[idx]) >= self.min_samples:
                    for j in vecinos[idx]:
                        if j not in visitado_local:
                            visitado_local.add(j)
                            cola.append(j)
            cluster_id += 1

        clusters = []
        for cid in range(cluster_id):
            mascara = etiqueta == cid
            if np.sum(mascara) >= self.min_samples:
                clusters.append(puntos[mascara])

        self.metricas = {
            "tiempo_s": time.time() - t0,
            "n_clusters": len(clusters),
            "n_ruido": int(np.sum(etiqueta == -1)),
        }
        return clusters


class SegmentadorCurvatura(SegmentadorNube):
    """
    Segmentacion por Curvatura.

    CONCEPTO DEL CURSO (Tema 11 - Caracteristicas locales):
    Clasifica puntos segun curvatura estimada por PCA en vecindario local:
    curvatura baja = superficie plana, curvatura alta = borde/esquina.
    """

    def __init__(self, k_vecinos=16, umbral_curvatura=0.05):
        super().__init__(
            "Segmentacion por Curvatura",
            "Tema 11: Caracteristicas locales - PCA para estimar geometria local"
        )
        self.k_vecinos = k_vecinos
        self.umbral_curvatura = umbral_curvatura

    def segmentar(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3]
        arbol = cKDTree(coords)
        _, indices = arbol.query(coords, k=self.k_vecinos + 1)
        curvaturas = np.zeros(len(coords))

        for i in range(len(coords)):
            vecinos = coords[indices[i, 1:]]
            centroid = vecinos.mean(axis=0)
            cov = np.cov((vecinos - centroid).T)
            eigenvalues = np.sort(np.linalg.eigvalsh(cov))
            suma = eigenvalues.sum()
            curvaturas[i] = eigenvalues[0] / suma if suma > 1e-10 else 0.0

        planos = puntos[curvaturas < self.umbral_curvatura]
        bordes = puntos[curvaturas >= self.umbral_curvatura]

        clusters = []
        if len(planos) > 10:
            clusters.append(planos)
        if len(bordes) > 10:
            clusters.append(bordes)

        self.metricas = {
            "tiempo_s": time.time() - t0,
            "n_clusters": len(clusters),
            "curvatura_media": float(np.mean(curvaturas)),
        }
        return clusters


def obtener_segmentadores():
    return {
        "ransac": SegmentadorRANSAC,
        "region_growing": SegmentadorCrecimientoRegiones,
        "euclidiano": ClusteringEuclidiano,
        "dbscan": SegmentadorDBSCAN,
        "curvatura": SegmentadorCurvatura,
    }
