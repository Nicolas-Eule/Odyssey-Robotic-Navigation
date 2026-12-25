#!/usr/bin/env python3
"""
point_features.py
Modulo de extraccion de caracteristicas de nubes de puntos 3D.
Basado en los fundamentos del curso de Vision de Maquina (UNAL).

Tema 10 - Representacion de caracteristicas y reduccion de dimensionalidad.
Tema 11 - Caracteristicas locales y emparejamiento.

Incluye: Normales PCA, Curvatura, FPFH, BoundingBox, Densidad, Momentos.
"""
import time
from abc import ABC, abstractmethod

import numpy as np
from scipy.spatial import cKDTree


class DescriptorNube(ABC):
    def __init__(self, nombre, concepto_curso):
        self.nombre = nombre
        self.concepto_curso = concepto_curso

    @abstractmethod
    def calcular(self, puntos):
        pass


class DescriptorNormales(DescriptorNube):
    """
    Estimacion de Normales por PCA.

    CONCEPTO DEL CURSO (Tema 10 - PCA, Tema 11 - Caracteristicas locales):
    Para cada punto, se construye la matriz de covarianza de sus K vecinos.
    Los autovalores y autovectores revelan la orientacion de la superficie.
    El autovector del menor autovalor es la normal.

    Aplicacion: fundamental para matching y segmentacion por regiones.
    """

    def __init__(self, k_vecinos=16):
        super().__init__(
            "Normales PCA",
            "Tema 10: PCA - analisis de componentes principales para orientacion 3D"
        )
        self.k_vecinos = k_vecinos

    def calcular(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3]
        arbol = cKDTree(coords)
        _, indices = arbol.query(coords, k=self.k_vecinos + 1)
        n = len(coords)
        normales = np.zeros((n, 3))

        for i in range(n):
            vecinos = coords[indices[i, 1:]]
            centroid = vecinos.mean(axis=0)
            cov = np.cov((vecinos - centroid).T)
            _, eigenvectors = np.linalg.eigh(cov)
            normales[i] = eigenvectors[:, 0]

        return {"normales": normales, "tiempo_s": time.time() - t0}


class DescriptorCurvatura(DescriptorNube):
    """
    Curvatura Principal y Media.

    CONCEPTO DEL CURSO (Tema 10 - Reduccion de dimensionalidad):
    A partir de autovalores de covarianza local:
    k1 = lambda_0 / suma (curvatura mayor), k2 = lambda_1 / suma (menor).
    Curvatura media = (k1 + k2) / 2. Curvatura gaussiana = k1 * k2.
    """

    def __init__(self, k_vecinos=16):
        super().__init__(
            "Curvatura Principal",
            "Tema 10: Autovalores de PCA para estimar geometria local"
        )
        self.k_vecinos = k_vecinos

    def calcular(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3]
        arbol = cKDTree(coords)
        _, indices = arbol.query(coords, k=self.k_vecinos + 1)
        n = len(coords)
        curv_mayor = np.zeros(n)
        curv_media = np.zeros(n)

        for i in range(n):
            vecinos = coords[indices[i, 1:]]
            cov = np.cov((vecinos - vecinos.mean(axis=0)).T)
            eigenvalues = np.sort(np.linalg.eigvalsh(cov))[::-1]
            suma = eigenvalues.sum()
            if suma > 1e-10:
                curv_mayor[i] = eigenvalues[0] / suma
                curv_media[i] = (eigenvalues[0] + eigenvalues[1]) / (2 * suma)

        return {
            "curvatura_mayor": curv_mayor,
            "curvatura_media": curv_media,
            "tiempo_s": time.time() - t0,
        }


class DescriptorFPFH(DescriptorNube):
    """
    Fast Point Feature Histograms (FPFH).

    CONCEPTO DEL CURSO (Tema 11 - Descriptores: SIFT, ORB):
    Descriptor local basado en histogramas de angulos entre normales.
    Similar en espiritu a SIFT pero para 3D: codifica la geometria local
    en un vector de 33 dimensiones. Robusto a rotaciones y ruido.
    """

    def __init__(self, k_vecinos=16, n_bins=11):
        super().__init__(
            "FPFH (Fast Point Feature Histograms)",
            "Tema 11: Descriptores locales - histograma angular 3D"
        )
        self.k_vecinos = k_vecinos
        self.n_bins = n_bins

    def _calcular_normales(self, coords):
        arbol = cKDTree(coords)
        _, indices = arbol.query(coords, k=self.k_vecinos + 1)
        n = len(coords)
        normales = np.zeros((n, 3))
        for i in range(n):
            vecinos = coords[indices[i, 1:]]
            cov = np.cov((vecinos - vecinos.mean(axis=0)).T)
            _, eigenvectors = np.linalg.eigh(cov)
            normales[i] = eigenvectors[:, 0]
        return normales, arbol, indices

    def calcular(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3]
        normales, arbol, indices = self._calcular_normales(coords)
        n = len(coords)
        spfh = np.zeros((n, 33))

        for i in range(n):
            hist = np.zeros(33)
            for j in indices[i, 1:]:
                uv = coords[j] - coords[i]
                uv_norm = np.linalg.norm(uv)
                if uv_norm < 1e-10:
                    continue
                d = uv / uv_norm
                alpha = np.dot(normales[i], d)
                phi = np.dot(normales[j], d)
                ni_proj = normales[i] - np.dot(normales[i], d) * d
                nj_proj = normales[j] - np.dot(normales[j], d) * d
                ni_norm, nj_norm = np.linalg.norm(ni_proj), np.linalg.norm(nj_proj)
                if ni_norm < 1e-10 or nj_norm < 1e-10:
                    theta = 0.0
                else:
                    cos_t = np.clip(np.dot(ni_proj / ni_norm, nj_proj / nj_norm), -1, 1)
                    theta = np.arccos(cos_t)

                ba = int(np.clip(((alpha + 1) / 2) * (self.n_bins - 1), 0, self.n_bins - 1))
                bp = int(np.clip(((phi + 1) / 2) * (self.n_bins - 1), 0, self.n_bins - 1))
                bt = int(np.clip((theta / np.pi) * (self.n_bins - 1), 0, self.n_bins - 1))
                hist[ba] += 1
                hist[self.n_bins + bp] += 1
                hist[2 * self.n_bins + bt] += 1

            s = hist.sum()
            if s > 0:
                hist /= s
            spfh[i] = hist

        fpfh = np.zeros((n, 33))
        for i in range(n):
            pesos = np.zeros(33)
            for j in indices[i, 1:]:
                dist = np.linalg.norm(coords[i] - coords[j])
                pesos += spfh[j] / (dist + 1e-10)
            s = pesos.sum()
            if s > 0:
                pesos /= s
            fpfh[i] = spfh[i] + pesos

        return {"fpfh": fpfh, "dim": 33, "tiempo_s": time.time() - t0}


class DescriptorBoundingBox(DescriptorNube):
    """
    Bounding Box y Dimensiones.

    CONCEPTO DEL CURSO (Tema 13 - Deteccion de objetos):
    Caja alineada (AABB) y orientada (OBB) con dimensiones, volumen,
    area y relacion de aspecto. Fundamental para deteccion y localizacion.
    """

    def __init__(self):
        super().__init__(
            "Bounding Box",
            "Tema 13: Deteccion de objetos - caja alineada y orientada 3D"
        )

    def calcular(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3]
        centro = coords.mean(axis=0)
        minimo, maximo = coords.min(axis=0), coords.max(axis=0)
        dim = maximo - minimo
        volumen = np.prod(dim)
        area = 2 * (dim[0]*dim[1] + dim[1]*dim[2] + dim[0]*dim[2])

        cov = np.cov(coords.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        obb_ext = eigenvectors.T @ coords.T
        obb_dim = obb_ext.max(axis=1) - obb_ext.min(axis=1)
        relacion_aspecto = obb_dim.max() / (obb_dim.min() + 1e-10)

        return {
            "centro": centro,
            "aabb_min": minimo,
            "aabb_max": maximo,
            "aabb_dimensiones": dim,
            "obb_dimensiones": obb_dim,
            "volumen": volumen,
            "area_superficial": area,
            "relacion_aspecto": relacion_aspecto,
            "n_puntos": len(puntos),
            "tiempo_s": time.time() - t0,
        }


class DescriptorDensidadLocal(DescriptorNube):
    """
    Densidad Local de Puntos.

    CONCEPTO DEL CURSO (Tema 12 - Clustering, Tema 10 - Reduccion dimensional):
    Vecinos dentro de un radio / volumen de esfera. Indica acumulacion
    de puntos (objetos) vs zonas vacias (fondo).
    """

    def __init__(self, radio=0.05):
        super().__init__("Densidad Local", "Tema 10+12: Densidad como feature de clustering")
        self.radio = radio

    def calcular(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3]
        arbol = cKDTree(coords)
        vol = (4.0 / 3.0) * np.pi * self.radio ** 3
        vecinos = arbol.query_ball_point(coords, self.radio)
        n_vecinos = np.array([len(v) for v in vecinos])
        densidad = n_vecinos / vol

        return {
            "densidad": densidad,
            "densidad_media": float(np.mean(densidad)),
            "densidad_std": float(np.std(densidad)),
            "tiempo_s": time.time() - t0,
        }


def extraer_todas(puntos):
    """Ejecuta todos los descriptores y retorna diccionario consolidado."""
    res = {}
    desc = DescriptorNormales()
    res["normales"] = desc.calcular(puntos)["normales"]
    desc = DescriptorCurvatura()
    r = desc.calcular(puntos)
    res["curvatura_mayor"] = r["curvatura_mayor"]
    res["curvatura_media"] = r["curvatura_media"]
    desc = DescriptorBoundingBox()
    res["bounding_box"] = desc.calcular(puntos)
    desc = DescriptorDensidadLocal()
    res["densidad"] = desc.calcular(puntos)["densidad"]
    return res
