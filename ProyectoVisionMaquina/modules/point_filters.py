#!/usr/bin/env python3
"""
punto3d.py
Modulo de filtros avanzados para procesamiento de nubes de puntos 3D.
Basado en los fundamentos del curso de Vision de Maquina (UNAL).

Tema 3 - Procesamiento de imagenes clasico: filtros espaciales, lineales vs no lineales.
Tema 4 - Analisis en frecuencia y multiescala.
Tema 8 - Morfologia matematica y vision estructural.

Cada filtro incluye referencia al concepto del curso que implementa.
"""
import time
from abc import ABC, abstractmethod

import numpy as np
from scipy.spatial import cKDTree


class FiltroNube(ABC):
    """Clase base para filtros de nubes de puntos."""

    def __init__(self, nombre, concepto_curso):
        self.nombre = nombre
        self.concepto_curso = concepto_curso
        self.metricas = {}

    @abstractmethod
    def aplicar(self, puntos):
        pass

    def evaluar(self, entrada, salida):
        n_ent = len(entrada)
        n_sal = len(salida)
        self.metricas = {
            "puntos_entrada": n_ent,
            "puntos_salida": n_sal,
            "puntos_eliminados": n_ent - n_sal,
            "ratio_compresion": 1.0 - (n_sal / n_ent) if n_ent > 0 else 0.0,
        }
        return self.metricas


class FiltroEstadisticoOutlier(FiltroNube):
    """
    Statistical Outlier Removal (SOR).

    CONCEPTO DEL CURSO (Tema 3 - Filtros espaciales no lineales):
    Equivalente al filtro de mediana en imagenes 2D. Para cada punto, calcula
    la distancia media a sus K vecinos mas cercanos. Si esa distancia supera
    un umbral estadistico (media + std * factor), el punto se descarta.

    Aplicacion: Elimina ruido impulsivo de sensores de profundidad (depth noise).
    """

    def __init__(self, k_vecinos=20, std_ratio=2.0):
        super().__init__(
            "Statistical Outlier Removal (SOR)",
            "Tema 3: Filtros espaciales no lineales - equivalente 3D al filtro de mediana"
        )
        self.k_vecinos = k_vecinos
        self.std_ratio = std_ratio

    def aplicar(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3]
        arbol = cKDTree(coords)
        distancias, _ = arbol.query(coords, k=self.k_vecinos + 1)
        distancias_medias = distancias[:, 1:].mean(axis=1)

        media = np.mean(distancias_medias)
        std = np.std(distancias_medias)
        umbral = media + self.std_ratio * std

        mascara = distancias_medias <= umbral
        puntos_filtrados = puntos[mascara]

        self.evaluar(puntos, puntos_filtrados)
        self.metricas["tiempo_s"] = time.time() - t0
        self.metricas["umbral"] = umbral
        return puntos_filtrados


class FiltroPorRadio(FiltroNube):
    """
    Radius Outlier Removal.

    CONCEPTO DEL CURSO (Tema 3 - Filtros espaciales):
    Filtro de densidad local: cuenta vecinos dentro de un radio. Si hay menos
    de M vecinos, el punto se elimina. Equivalente a umbralizacion en el
    dominio de densidad 3D.
    """

    def __init__(self, radio=0.05, min_vecinos=10):
        super().__init__(
            "Filtro por Radio (Radius Outlier)",
            "Tema 3: Filtros espaciales - umbralizacion por densidad local"
        )
        self.radio = radio
        self.min_vecinos = min_vecinos

    def aplicar(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3]
        arbol = cKDTree(coords)
        conteos = arbol.query_ball_point(coords, self.radio)
        mascara = np.array([len(v) >= self.min_vecinos for v in conteos])
        puntos_filtrados = puntos[mascara]

        self.evaluar(puntos, puntos_filtrados)
        self.metricas["tiempo_s"] = time.time() - t0
        return puntos_filtrados


class FiltroVoxelGrid(FiltroNube):
    """
    Voxel Grid Downsampling.

    CONCEPTO DEL CURSO (Tema 4 - Analisis multiescala):
    Reduccion por rejilla volumetrica. Divide el espacio en celdas cubicas
    y reemplaza cada celda por su centroide. Equivalente al downsampling
    en imagenes 2D (piramide de imagenes).

    Relacion con piramides de imagenes y receptive fields (Tema 4, 6).
    """

    def __init__(self, voxel_size=0.01):
        super().__init__(
            "Voxel Grid Downsampling",
            "Tema 4: Analisis multiescala - piramide de puntos equivalente a piramide de imagenes"
        )
        self.voxel_size = voxel_size

    def aplicar(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3].astype(np.float64)
        voxel_indices = np.floor(coords / self.voxel_size).astype(np.int32)

        _, unique_inverse = np.unique(voxel_indices, axis=0, return_inverse=True)

        n_voxels = len(np.unique(unique_inverse))
        puntos_filtrados = np.zeros((n_voxels, puntos.shape[1]), dtype=puntos.dtype)
        for i in range(n_voxels):
            mascara = unique_inverse == i
            puntos_filtrados[i] = puntos[mascara].mean(axis=0)

        self.evaluar(puntos, puntos_filtrados)
        self.metricas["tiempo_s"] = time.time() - t0
        self.metricas["n_voxels"] = n_voxels
        return puntos_filtrados


class FiltroGaussiano3D(FiltroNube):
    """
    Filtro Pasabajos Gaussiano 3D.

    CONCEPTO DEL CURSO (Tema 3 - Filtros lineales, Tema 4 - Analisis en frecuencia):
    Convolucion gaussiana en 3D. Suaviza ruido de alta frecuencia. El kernel
    gaussiano es el unico filtro que es optimal en dominio tiempo-frecuencia
    (principio de incertidumbre de Heisenberg).
    Relacion con kernels convolucionales (Tema 3) y receptive fields (Tema 6).
    """

    def __init__(self, sigma=0.01, k_vecinos=16):
        super().__init__(
            "Filtro Gaussiano 3D",
            "Tema 3+4: Filtros lineales + dominio de frecuencia - convolucion gaussiana"
        )
        self.sigma = sigma
        self.k_vecinos = k_vecinos

    def aplicar(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3].copy()
        arbol = cKDTree(coords)
        distancias, indices = arbol.query(coords, k=self.k_vecinos + 1)

        pesos = np.exp(-(distancias[:, 1:] ** 2) / (2 * self.sigma ** 2))
        pesos_suma = pesos.sum(axis=1, keepdims=True)
        pesos_suma[pesos_suma == 0] = 1.0
        pesos_norm = pesos / pesos_suma

        vecinos_coords = coords[indices[:, 1:]]
        coords_suavizadas = np.sum(vecinos_coords * pesos_norm[:, :, np.newaxis], axis=1)

        puntos_filtrados = puntos.copy()
        puntos_filtrados[:, :3] = coords_suavizadas

        self.evaluar(puntos, puntos_filtrados)
        self.metricas["tiempo_s"] = time.time() - t0
        return puntos_filtrados


class FiltroMorfologico3D(FiltroNube):
    """
    Filtro Morfologico 3D: Apertura y Cierre.

    CONCEPTO DEL CURSO (Tema 8 - Morfologia matematica):
    - Apertura = Erosion seguida de Dilatacion: elimina protuberancias pequenas
    - Cierre = Dilatacion seguida de Erosion: rellena huecos pequenos
    Operadores morfológicos adaptados al dominio 3D.

    Teoria de reticulos completos aplicada a nubes de puntos.
    """

    def __init__(self, radio=0.03, operacion="apertura"):
        super().__init__(
            "Morfologico 3D ({})".format(operacion),
            "Tema 8: Morfologia matematica - operadores de erosion y dilatacion en 3D"
        )
        self.radio = radio
        self.operacion = operacion

    def erosionar(self, puntos):
        coords = puntos[:, :3]
        arbol = cKDTree(coords)
        mascaras = arbol.query_ball_point(coords, self.radio)
        n_min = max(1, int(len(puntos) * 0.001))
        mascara = np.array([len(v) >= n_min for v in mascaras])
        return puntos[mascara]

    def dilatar(self, filtrados, originales):
        if len(filtrados) == 0:
            return originales
        arbol = cKDTree(originales[:, :3])
        mascaras = arbol.query_ball_point(filtrados[:, :3], self.radio)
        indices = sorted(set(idx for m in mascaras for idx in m))
        return originales[indices]

    def aplicar(self, puntos):
        t0 = time.time()
        if self.operacion == "apertura":
            temporal = self.erosionar(puntos)
            resultado = self.dilatar(temporal, puntos)
        elif self.operacion == "cierre":
            temporal = self.dilatar(puntos, puntos)
            resultado = self.erosionar(temporal)
        else:
            resultado = puntos

        self.evaluar(puntos, resultado)
        self.metricas["tiempo_s"] = time.time() - t0
        return resultado


class FiltroRangoProfundidad(FiltroNube):
    """
    Filtro por Rango de Profundidad.

    CONCEPTO DEL CURSO (Tema 2 - Sistemas de adquisicion, Tema 3 - Umbralizacion):
    Elimina puntos fuera de un rango Z valido. Equivalente a umbralizacion
    en el dominio de profundidad. Sensor de profundidad tiene rango limitado.
    """

    def __init__(self, z_min=0.1, z_max=3.0):
        super().__init__(
            "Rango de Profundidad",
            "Tema 2+3: Adquisicion de imagen + Umbralizacion en profundidad"
        )
        self.z_min = z_min
        self.z_max = z_max

    def aplicar(self, puntos):
        t0 = time.time()
        z = puntos[:, 2]
        mascara = (z >= self.z_min) & (z <= self.z_max)
        puntos_filtrados = puntos[mascara]

        self.evaluar(puntos, puntos_filtrados)
        self.metricas["tiempo_s"] = time.time() - t0
        return puntos_filtrados


class FiltroPasabajosMediana(FiltroNube):
    """
    Filtro de Mediana 3D.

    CONCEPTO DEL CURSO (Tema 3 - Filtros no lineales):
    Reemplaza cada punto por la mediana de sus vecinos. Mas robusto que
    el gaussiano ante outliers extremos. Preserva bordes mejor que la media.
    """

    def __init__(self, k_vecinos=10):
        super().__init__(
            "Pasabajos Mediana 3D",
            "Tema 3: Filtros no lineales - mediana como estimador robusto"
        )
        self.k_vecinos = k_vecinos

    def aplicar(self, puntos):
        t0 = time.time()
        coords = puntos[:, :3]
        arbol = cKDTree(coords)
        _, indices = arbol.query(coords, k=self.k_vecinos + 1)

        puntos_filtrados = puntos.copy()
        for i in range(len(puntos)):
            vecinos = puntos[indices[i, 1:]]
            puntos_filtrados[i, :3] = np.median(vecinos[:, :3], axis=0)

        self.evaluar(puntos, puntos_filtrados)
        self.metricas["tiempo_s"] = time.time() - t0
        return puntos_filtrados


class FiltroCadenaMorfologica(FiltroNube):
    """
    Cadena Morfologica Multiescala.

    CONCEPTO DEL CURSO (Tema 4 + Tema 8):
    Combinacion de analisis multiescala (Tema 4) con morfologia matematica
    (Tema 8). Aplica apertura con radios crecientes para eliminar ruido
    en multiples escalas, similar a un filtro wavelet morfologico.
    """

    def __init__(self, radio_base=0.01, niveles=3):
        super().__init__(
            "Cadena Morfologica ({} niveles)".format(niveles),
            "Tema 4+8: Analisis multiescala + Morfologia matematica"
        )
        self.radio_base = radio_base
        self.niveles = niveles

    def aplicar(self, puntos):
        t0 = time.time()
        resultado = puntos.copy()
        for nivel in range(1, self.niveles + 1):
            radio = self.radio_base * nivel
            filtro = FiltroMorfologico3D(radio=radio, operacion="apertura")
            resultado = filtro.aplicar(resultado)

        self.evaluar(puntos, resultado)
        self.metricas["tiempo_s"] = time.time() - t0
        return resultado


def obtener_filtros():
    """Retorna diccionario de todos los filtros disponibles."""
    return {
        "sor": FiltroEstadisticoOutlier,
        "radio": FiltroPorRadio,
        "voxel": FiltroVoxelGrid,
        "gaussiano": FiltroGaussiano3D,
        "morfol_apertura": lambda: FiltroMorfologico3D(operacion="apertura"),
        "morfol_cierre": lambda: FiltroMorfologico3D(operacion="cierre"),
        "rango_z": FiltroRangoProfundidad,
        "mediana": FiltroPasabajosMediana,
        "cadena_morf": FiltroCadenaMorfologica,
    }
