# Proyecto: Optimizacion de la Deteccion de Objetos en Nubes de Puntos 3D mediante Algoritmos de Procesamiento y Metaheuristicas

## Universidad Nacional de Colombia - Sede Bogota
### Maestria en Ingenieria - Automatizacion Industrial
### Curso: Vision de Maquina (2019170)

**Profesor:** Flavio Prieto, PhD  
**Grupo de Investigacion:** GAUNAL - Grupo de Automatica de la Universidad Nacional

---

## Indice

1. [Resumen del Proyecto](#1-resumen-del-proyecto)
2. [Conceptos del Curso Aplicados](#2-conceptos-del-curso-aplicados)
3. [Arquitectura del Sistema](#3-arquitectura-del-sistema)
4. [Datasets Utilizados](#4-datasets-utilizados)
5. [Algoritmos Implementados](#5-algoritmos-implementados)
6. [Flujo de Ejecucion Completo](#6-flujo-de-ejecucion-completo)
7. [Aplicaciones en Robotica](#7-aplicaciones-en-robotica)
8. [Resultados Esperados](#8-resultados-esperados)
9. [Posibilidades de Mejora](#9-posibilidades-de-mejora)
10. [Integracion con Camara Luxonis OAK-D-IoT-40](#10-integracion-con-camara-luxonis-oak-d-iot-40)
11. [Conclusiones](#11-conclusiones)
12. [Referencias](#12-referencias)

---

## 1. Resumen del Proyecto

Este proyecto implementa un pipeline completo de procesamiento y optimizacion de nubes de puntos 3D, con el objetivo de mejorar la deteccion automatica de objetos en entornos reales. El sistema toma como entrada datos obtenidos con sensores de profundidad (depth cameras) y aplica una cadena de algoritmos de Vision de Maquina que incluyen filtrado, segmentacion, extraccion de caracteristicas y optimizacion de parametros mediante algoritmos evolutivos.

El proyecto demuestra como los fundamentos teoricos de un curso de Vision de Maquina se traducen en un sistema funcional capaz de:
- Recibir una nube de puntos cruda de un sensor de profundidad
- Eliminar ruido y reducir la complejidad computacional
- Segmentar la escena en objetos individuales
- Extraer caracteristicas geometricas de cada objeto
- Optimizar automaticamente los parametros del pipeline

Toda la implementacion es open-source y esta disenada para ejecutarse en plataformas de bajo costo, incluyendo sistemas embebidos como Raspberry Pi.

---

## 2. Conceptos del Curso Aplicados

El proyecto integra conceptos de 11 de los 15 temas del syllabus del curso de Vision de Maquina:

### Tema 1 - Introduccion a la Vision por Computador
- Definicion del problema: interpretacion de datos 3D para reconstruccion del entorno
- Aplicacion en robotica: navegacion, manipulation y percepcion ambiental
- Herramientas: Python, Open3D, NumPy, SciPy

### Tema 2 - Fundamentos de la Imagen Digital y su Procesamiento
- **Sistemas de adquisicion**: La nube de puntos se obtiene de sensores RGB-D que combinan imagen colorida con mapa de profundidad
- **Modelo pinhole**: La conversion de coordenadas de imagen (u, v, Z) a coordenadas 3D (X, Y, Z) se basa en el modelo de proyeccion pinhole:
  ```
  X = (u - cx) * Z / fx
  Y = (v - cy) * Z / fy
  ```
  Donde (fx, fy) son las distancias focales y (cx, cy) el punto principal de la camara
- **Calibracion**: Las matrices intrinsecas y de distorsion permiten corregir aberraciones opticas antes de generar la nube de puntos
- **Sistemas de coordenadas**: Transformaciones entre el sistema de la camara, el del robot y el del mundo

### Tema 3 - Procesamiento de Imagenes Clasico
- **Filtros espaciales lineales**: El filtro Gaussiano 3D aplica una convolucion con kernel gaussiano para suavizar ruido de alta frecuencia en la nube de puntos. Equivalente a la convolucion gaussiana en imagenes 2D
- **Filtros espaciales no lineales**: 
  - El filtro de mediana 3D reemplaza cada punto por la mediana de sus vecinos, siendo mas robusto ante outliers que la media
  - El Statistical Outlier Removal (SOR) calcula la distancia media a K vecinos y elimina puntos cuya distancia media supera un umbral estadistico. Equivalente al filtro de mediana adaptativo
- **Umbralizacion**: El filtro por rango de profundidad elimina puntos fuera de un intervalo Z valido, equivalente a la umbralizacion en el dominio de profundidad
- **Filtros de densidad**: El filtro por radio cuenta vecinos dentro de una esfera y elimina puntos con baja densidad local

### Tema 4 - Analisis en Frecuencia y Multiescala
- **Piramide de imagenes**: El Voxel Grid funciona como piramide de puntos, reduciendo la resolucion de forma uniforme preservando la estructura global de la escena
- **Analisis multiresolucion**: La cadena morfologica aplica operadores con radio creciente, equivalente al analisis wavelet en multiples escalas
- **Receptive fields**: El tamano del vecindario K en filtros y descriptores determina la escala de analisis local
- **Relacion con CNN**: La jerarquia de features en redes convolucionales (bordes -> texturas -> objetos) se refleja en el procesamiento multiescala de nubes de puntos

### Tema 5 - Redes Neuronales: Fundamentos
- **Optimizacion de hiperparametros**: Los algoritmos NSGA-II, PSO y la busqueda basada en modelo buscan automaticamente la mejor configuracion del pipeline. La analogia con redes neuronales:
  - Hiperparametros de la red <-> Parametros del pipeline (voxel_size, tolerancia, etc.)
  - Funcion de perdida <-> Funcion objetivo: F1 score, pureza, tiempo de ejecucion
  - Gradient descent <-> Algoritmos evolutivos y busqueda bayesiana
  - Learning rate <-> Tasa de mutacion (NSGA-II) / coeficiente de inercia (PSO)
  - Batch size <-> Tamano de poblacion
  - Epochs <-> Generaciones / iteraciones
  - Validation set <-> Evaluacion en subconjunto de la nube

### Tema 8 - Morfologia Matematica y Vision Estructural
- **Operadores morfologicos en 3D**:
  - Erosion: elimina puntos que no tienen suficientes vecinos dentro de un radio
  - Dilatacion: agrega puntos cercanos a los existentes, rellenando huecos
  - Apertura (erosion + dilatacion): elimina protuberancias pequenas (ruido positivo)
  - Cierre (dilatacion + erosion): rellena huecos pequenos (ruido negativo)
- **Cadena morfologica**: Combinacion de aperturas con radio creciente para filtrado multiescala, similar a un filtro wavelet morfologico
- **Teoria de reticulos completos**: Los operadores morfologicos 3D preservan las propiedades algebraicas de los operadores en imagenes binarias

### Tema 10 - Representacion de Caracteristicas y Reduccion de Dimensionalidad
- **PCA (Analisis de Componentes Principales)**: Estimacion de normales de superficie mediante autodecomposicion de la matriz de covarianza local. El autovector asociado al menor autovalor es la normal a la superficie
- **Curvatura**: A partir de los autovalores de la covarianza local se calcula la curvatura mayor, menor, media y gaussiana. Indica si un punto pertenece a un plano (curvatura baja) o a un borde/esquina (curvatura alta)
- **Curse of dimensionality**: Los descriptores de alta dimension (FPFH: 33D) requieren tecnicas de reduccion o seleccion para ser eficientes

### Tema 11 - Caracteristicas Locales y Emparejamiento
- **FPFH (Fast Point Feature Histograms)**: Descriptor local 33-dimensional basado en histogramas de angulos entre normales de pares de vecinos. Equivalente 3D de SIFT:
  - SIFT codifica gradientes de intensidad en 2D
  - FPFH codifica relaciones angulares entre normales en 3D
  - Ambos son robustos a rotacion y ruido
- **RANSAC**: Algoritmo de estimacion robusta para detectar planos en la nube. Selecciona puntos aleatorios, ajusta un modelo plano, cuenta inliers, y repite para encontrar el mejor ajuste. Fundamentado en matching geometrico
- **Matching**: El emparejamiento de descriptores FPFH entre escenas permite reconstruccion y reconocimiento de objetos

### Tema 12 - Segmentacion de Imagenes
- **Clustering Euclidiano**: Segmentacion por conectividad, agrupa puntos dentro de un radio T con expansion recursiva. Equivalente a componentes conectadas en 2D
- **DBSCAN**: Clustering basado en densidad que detecta clusters de forma arbitraria e identifica automaticamente puntos de ruido
- **Region Growing**: Expansion semillas basada en similitud de normales y curvatura. Equivalente a flood fill en 3D
- **Segmentacion por curvatura**: Clasifica puntos en planos vs bordes segun la curvatura estimada por PCA

### Tema 13 - Deteccion y Segmentacion Profunda
- **Bounding boxes 3D**: Caja alineada (AABB) y orientada (OBB) para localizar y dimensionar objetos detectados
- **Relacion con YOLO/SSD**: Los metodos clasicos de deteccion en nube de puntos (clustering + bounding box) son la base sobre la que construyen las arquitecturas profundas modernas

---

## 3. Arquitectura del Sistema

```
[SENSOR DE PROFUNDIDAD - OAK-D / Intel RealSense / Kinect]
        |
        v
[CAPTURA] Convierte RGB-D a nube de puntos (X, Y, Z, R, G, B)
        |
        v
[FILTRADO] Elimina ruido y reduce puntos
    |-- Rango Z (Tema 3: Umbralizacion)
    |-- Voxel Grid (Tema 4: Multiescala)
    |-- SOR (Tema 3: Filtro no lineal)
    |-- Gaussiano 3D (Tema 3: Convolucion)
    |-- Morfologico 3D (Tema 8: Apertura/Cierre)
        |
        v
[SEGMENTACION] Separa la escena en objetos individuales
    |-- RANSAC (Tema 11: Estimacion robusta)
    |-- Clustering Euclidiano (Tema 12: Conectividad)
    |-- DBSCAN (Tema 12: Densidad)
    |-- Region Growing (Tema 12: Expansion semilla)
    |-- Curvatura (Tema 11: PCA local)
        |
        v
[CARACTERISTICAS] Describe la geometria de cada objeto
    |-- Normales PCA (Tema 10)
    |-- Curvatura (Tema 10)
    |-- FPFH (Tema 11: Descriptor 33D)
    |-- Bounding Box (Tema 13)
    |-- Densidad Local (Tema 10+12)
        |
        v
[OPTIMIZACION] Busca la mejor configuracion del pipeline
    |-- NSGA-II (Tema 5: Algoritmo evolutivo multi-objetivo)
    |-- PSO (Tema 5: Enjambre de particulas)
    |-- Busqueda Bayesiana (Tema 5: Hiperparametros con GP)
        |
        v
[RECONOCIMIENTO DEL ENTORNO] Objetos detectados con sus propiedades
```

### Estructura de Archivos

```
ProyectoVisionMaquina/
├── download_datasets.py              Descarga automatica de 8+ datasets
├── requirements.txt                  Dependencias del proyecto
├── modules/
│   ├── point_filters.py              9 filtros 3D (Tema 3, 4, 8)
│   ├── point_segmentation.py         5 algoritmos de segmentacion (Tema 11, 12)
│   ├── point_features.py             5 descriptores geometricos (Tema 10, 11)
│   └── point_optimizer.py            4 algoritmos de optimizacion (Tema 5)
├── notebooks/
│   └── Proyecto_Vision_Maquina_UNAL.ipynb  Notebook principal (12 secciones)
├── datasets/
│   ├── raw/                          Archivos PLY/PCD descargados
│   └── processed/                    Nubes procesadas
└── results/                          Metricas y graficas generadas
```

---

## 4. Datasets Utilizados

El proyecto trabaja con multiples datasets de diferentes fuentes, representando distintos tipos de escenas y sensores:

| Dataset | Tipo | Fuente | Puntos | Descripcion |
|---------|------|--------|--------|-------------|
| Living Room PLY | Escena indoor | Redwood RGB-D (Open3D) | ~196k | Sala de estar con muebles, paredes, piso |
| Living Room PCD | Escena indoor | Redwood RGB-D (Open3D) | ~196 | Mismo escenario en formato PCD para comparacion |
| Stanford Bunny | Objeto escaneado | Stanford 3D Scanning | ~10k | Objeto clasico para validar algoritmos basicos |
| Armadillo | Objeto complejo | Stanford 3D Scanning | ~15k | Objeto con geometria articulada y alta curvatura |
| Happy Buddha | Objeto detallado | Stanford 3D Scanning | ~15k | Superficie con alta variabilidad geometrica |
| Eagle | Objeto organico | Open3D | ~20k | Objeto con forma irregular |
| Demo Scene | Escena indoor | Open3D | ~100k | Escena con sillas y mesas |
| LivingRoom Multiple | Multi-frame (57) | Redwood RGB-D | Variable | Multiples vistas de la misma escena |
| Office Multiple | Multi-frame (53) | Redwood RGB-D | Variable | Escena de oficina con geometria rectilinea |

### Fuentes de Datasets

- **Open3D Built-in**: Se descargan automaticamente la primera vez que se ejecuta el notebook. Almacena en `~/open3d_data/download/`
- **Stanford 3D Scanning Repository**: http://graphics.im.ntu.edu.tw/~robin/courses/cg03/model/
- **PCL Data Repository**: https://github.com/PointCloudLibrary/data
- **Redwood RGB-D Dataset**: Integrado en Open3D

---

## 5. Algoritmos Implementados

### 5.1 Filtros de Procesamiento (point_filters.py)

| Filtro | Tipo | Parametros | Concepto del Curso |
|--------|------|------------|---------------------|
| Rango de Profundidad | Umbralizacion | z_min, z_max | Tema 3: Umbralizacion en profundidad |
| Voxel Grid | Muestreo | voxel_size | Tema 4: Piramide de puntos |
| SOR (Statistical Outlier Removal) | Estadistico | k_vecinos, std_ratio | Tema 3: Filtro no lineal |
| Filtro por Radio | Densidad | radio, min_vecinos | Tema 3: Umbralizacion por densidad |
| Gaussiano 3D | Lineal | sigma, k_vecinos | Tema 3: Convolucion + Tema 4: Frecuencia |
| Mediana 3D | No lineal | k_vecinos | Tema 3: Estimador robusto |
| Apertura Morfologica | Morfologico | radio | Tema 8: Erosion + Dilatacion |
| Cierre Morfologico | Morfologico | radio | Tema 8: Dilatacion + Erosion |
| Cadena Morfologica | Multiescala | radio_base, niveles | Tema 4 + Tema 8 |

### 5.2 Algoritmos de Segmentacion (point_segmentation.py)

| Metodo | Tipo | Parametros | Concepto del Curso |
|--------|------|------------|---------------------|
| RANSAC | Model-based | max_distancia, max_iter | Tema 11: Matching y RANSAC |
| Region Growing | Seed-based | k_vecinos, angulo_umbral, curvatura_umbral | Tema 12: Segmentacion por regiones |
| Clustering Euclidiano | Connectivity | tolerancia, min_puntos | Tema 12: Clustering |
| DBSCAN | Density-based | eps, min_samples | Tema 12: Clustering basado en densidad |
| Segmentacion por Curvatura | Feature-based | k_vecinos, umbral_curvatura | Tema 11: Caracteristicas locales |

### 5.3 Descriptores de Caracteristicas (point_features.py)

| Descriptor | Dimension | Concepto del Curso |
|------------|-----------|---------------------|
| Normales PCA | 3D por punto | Tema 10: PCA para orientacion |
| Curvatura Principal | 1D por punto | Tema 10: Autovalores de covarianza |
| FPFH | 33D por punto | Tema 11: Descriptores locales (equiv. SIFT) |
| BoundingBox | 6D por nube | Tema 13: Deteccion y localizacion |
| Densidad Local | 1D por punto | Tema 10+12: Feature para clustering |

### 5.4 Algoritmos de Optimizacion (point_optimizer.py)

| Metodo | Tipo | Concepto del Curso |
|--------|------|---------------------|
| NSGA-II | Evolutivo multi-objetivo | Tema 5: Optimizacion de hiperparametros |
| NSGA-III | Evolutivo multi-objetivo + direcciones de referencia | Tema 5: Extension de NSGA-II para mas objetivos |
| PSO | Enjambre de particulas | Tema 5: Optimizacion basada en poblacion |
| Busqueda Bayesiana | Bayesian optimization | Tema 5: Hiperparametros con Gaussian Processes |

---

## 6. Flujo de Ejecucion Completo

### 6.1 Preparacion del Entorno

```bash
# Instalar Python 3.11 (requerido para compatibilidad con Open3D)
# Descargar desde: https://www.python.org/downloads/release/python-3119/

# Instalar dependencias
py -3.11 -m pip install numpy scipy open3d matplotlib jupyter notebook

# Navegar a la carpeta del proyecto
cd "C:\Users\usuario\Documents\ProyectoVisionMaquina"

# Descargar datasets (una sola vez)
py -3.11 download_datasets.py

# Abrir Jupyter Notebook
py -3.11 -m jupyter notebook notebooks\Proyecto_Vision_Maquina_UNAL.ipynb
```

### 6.2 Ejecucion del Notebook

El notebook contiene 12 secciones que se ejecutan secuencialmente:

1. **Configuracion**: Importacion de librerias y modulos
2. **Adquisicion de datos**: Descarga y carga de 5 datasets 3D
3. **Filtrado**: Comparacion de 10 filtros con metricas de rendimiento
4. **Pipeline optimizado**: Cadena de filtrado secuencial (Rango Z + Voxel + SOR)
5. **Segmentacion**: Aplicacion de 5 metodos y comparacion visual
6. **Caracteristicas**: Extraccion de normales, curvatura, densidad
7. **FPFH**: Descriptor local 33D con visualizacion de histogramas
8. **Morfologia 3D**: Efecto de apertura y cierre con diferentes radios
9. **Optimizacion**: NSGA-II, PSO y Busqueda Bayesiana con graficas de convergencia
10. **Pipeline completo**: Integracion con parametros optimizados
11. **Analisis multiescala**: Piramide de puntos a diferentes resoluciones
12. **Conclusiones**: Mapa de conceptos del curso aplicados

---

## 7. Aplicaciones en Robotica

### 7.1 Navegacion y Mapeo

La segmentacion de la nube de puntos permite identificar:
- **Pisos y superficies de apoyo**: Mediante RANSAC para detectar planos horizontales
- **Obstaculos**: Clustering Euclidiano o DBSCAN para separar objetos del fondo
- **Paredes y estructuras**: Segmentacion por curvatura para identificar superficies verticales

Esto es fundamental para SLAM (Simultaneous Localization and Mapping) y planificacion de trayectorias en robots moviles.

### 7.2 Manipulation de Objetos

Los descriptores geometricos (FPFH, bounding box, curvatura) permiten:
- **Identificacion de objetos**: Matching de descriptores entre la escena actual y una base de datos de objetos conocidos
- **Estimacion de pose**: Alineacion de nubes de puntos mediante ICP (Iterative Closest Point) usando descriptores como inicializacion
- **Agarre**: Determinar la mejor orientacion y punto de agarre segun la geometria del objeto

### 7.3 Inspeccion Industrial

- **Deteccion de defectos**: Comparacion de la nube de puntos de un objeto fabricado contra el modelo CAD de referencia
- **Medicion dimensional**: Bounding boxes y distancias entre puntos para verificacion de tolerancias
- **Clasificacion de piezas**: Descriptores FPFH para distinguir entre tipos de componentes

### 7.4 Entornos Hospitalarios y de Asistencia

- **Asistencia a pacientes**: Deteccion de personas y objetos en entornos de cuidado de la salud
- **Navegacion indoor**: Mapas de espacios interiores para robots de servicio
- **Monitoreo de actividad**: Seguimiento de cambios en el entorno a lo largo del tiempo

### 7.5 Robotica Agricola

- **Deteccion de cultivos**: Segmentacion de plantas vs suelo vs obstaculos
- **Cosecha selectiva**: Identificacion de frutas o verduras maduras segun forma y color
- **Navegacion en campo**: Mapeo de terrenos irregulares

---

## 8. Resultados Esperados

### 8.1 Metricas de Rendimiento

| Metrica | Descripcion | Rango Esperado |
|---------|-------------|----------------|
| Indice de Calidad (IC) | Media armonica de pureza y retencion (CUSTOM, NO es F1 estandar) | 0.0 - ~2.0 |
| Compresion | Reduccion de puntos tras filtrado | 70-95% |
| Pureza (Purity) | Proporcion del cluster mas grande | 0.0 - 10.0 (truncado) |
| Dunn Index | Separacion entre clusters | > 0 (mayor = mejor) |
| IoU 3D | Interseccion sobre union de bounding boxes | 0.0 - 1.0 |
| Precision | Detecciones correctas / total detectadas | 0.0 - 1.0 |
| Recall | Objetos reales detectados / total reales | 0.0 - 1.0 |
| F1 Score | Media armonica de precision y recall | 0.0 - 1.0 |
| Throughput | Puntos procesados por segundo | > 1000 pps |

> **Nota**: El Indice de Calidad (IC) utilizado por los optimizadores NO es el F1-score de clasificacion. Es un indice custom que combina purity (que puede exceder 1.0) con compresion. Rango practico: [0, ~2.0].

### 8.2 Comparativa de Algoritmos de Optimizacion

| Algoritmo | Ventaja | Desventaja | Caso de Uso |
|-----------|---------|------------|-------------|
| NSGA-II | Multi-objetivo, frente de Pareto | Mas lento | Cuando se necesitan multiples metricas |
| NSGA-III | Multi-objetivo + diversidad por referencia | Mas complejo | Mas de 3 objetivos, diversidad uniforme |
| PSO | Rapido, simple de implementar | Mono-objetivo | Optimizacion rapida de una metrica |
| Busqueda Bayesiana | Eficiente en evaluaciones | Requiere surrogate model | Cuando cada evaluacion es costosa |

### 8.3 Rendimiento en Diferentes Plataformas

> Valores estimados para orientar el diseño. No provienen de mediciones.

| Plataforma | RAM | Tiempo Pipeline Completo | Throughput |
|------------|-----|-------------------------|------------|
| PC Escritorio (Intel i7, 16GB) | 16 GB | ~2-5 segundos | ~50k pps |
| Raspberry Pi 5 (8GB) | 8 GB | ~10-30 segundos | ~10k pps |
| Raspberry Pi 4 (4GB) | 4 GB | ~30-120 segundos | ~3k pps |

---

## 9. Posibilidades de Mejora

### 9.1 Filtrado Avanzado

| Mejora | Descripcion | Dificultad |
|--------|-------------|------------|
| Filtro bilateral 3D | Suaviza preservando bordes usando distancia espacial + diferencia de profundidad | Media |
| Filtro adaptativo | Ajusta parametros del filtro segun la densidad local de la nube | Media |
| Deep learning denoiser | Red neuronal que aprende a eliminar ruido especifico del sensor | Alta |
| Filtro por color | Usa informacion RGB para mejorar segmentacion (color + geometria) | Baja |
| Filtro por intensidad | Si el sensor proporciona intensidad, usar como feature adicional | Baja |

### 9.2 Segmentacion Mejorada

| Mejora | Descripcion | Dificultad |
|--------|-------------|------------|
| Segmentacion semantica | Clasificar cada punto: piso, pared, mesa, silla, persona, etc. | Alta |
| Segmentacion instance-level | Separar instancias individuales del mismo tipo de objeto | Alta |
| CRF post-procesamiento | Conditional Random Field para refinar fronteras de segmentacion | Media |
| Segmentacion jerarquica | Clustering multinivel: escena -> zonas -> objetos -> partes | Alta |
| Graph Cut | Formulacion como corte de grafo para optimizar fronteras | Media |

### 9.3 Descriptores y Matching

| Mejora | Descripcion | Dificultad |
|--------|-------------|------------|
| SHOT descriptors | Descriptor 320D mas robusto que FPFH para matching | Media |
| Point Feature Histograms | Histogramas de distancias inter-punto | Baja |
| Deep features | PointNet/PointNet++ para aprender descriptores | Alta |
| Matching multi-escena | Correspondencias entre multiples vistas del mismo entorno | Alta |
| Descriptor fusion | Combinar FPFH + color + intensidad | Baja |

### 9.4 Optimizacion

| Mejora | Descripcion | Dificultad |
|--------|-------------|------------|
| NSGA-III | Implementado: Extension de NSGA-II con direcciones de referencia Das-Dennis | Completado |
| CMA-ES | Evolucion estrategia covariance para optimizacion continua | Media |
| Bayesian Optimization con GP | Gaussian Process con kernels especializados | Media |
| Multi-fidelity | Evaluar en subconjuntos pequenos primero, luego en completo | Alta |
| Transfer learning de parametros | Reutilizar optimizaciones de escenas similares | Alta |
| Optimizacion online | Ajustar parametros en tiempo real mientras el robot opera | Alta |

### 9.5 Pipeline Completo

| Mejora | Descripcion | Dificultad |
|--------|-------------|------------|
| Deep learning end-to-end | Red neuronal que va de nube cruda a detecciones | Alta |
| Fusion RGB-D profunda | Combinar caracteristicas de imagen 2D con nube 3D | Alta |
| Temporal tracking | Seguimiento de objetos a lo largo del tiempo (Tema 14) | Media |
| SLAM visual + nube de puntos | Integrar SLAM con procesamiento 3D | Alta |
| Reconocimiento de escenas | Clasificar el tipo de entorno (oficina, cocina, hospital) | Alta |

### 9.6 Visualizacion e Interfaz

| Mejora | Descripcion | Dificultad |
|--------|-------------|------------|
| Dashboard web | Interfaz web con Three.js para visualizar nubes en tiempo real | Media |
| Real-time visualization | Visualizacion continua durante la ejecucion del pipeline | Media |
| Export a formatos estandarar | Soporte para PCD, LAS, E57, RCP | Baja |
| GUI desktop | Aplicacion de escritorio con PyQt/Tkinter | Media |
| Reportes automaticos | Generacion de PDF con metricas y graficas | Baja |

### 9.7 Integracion con Hardware

| Mejora | Descripcion | Dificultad |
|--------|-------------|------------|
| ROS 2 integration | Nodos ROS2 para publicar resultados | Media |
| Edge computing | Ejecucion optimizada en dispositivos embebidos | Alta |
| Multi-sensor fusion | Combinar datos de multiples camaras de profundidad | Alta |
| GPU acceleration | Usar CUDA/OpenCL para paralelizar filtros | Alta |
| FPGA acceleration | Implementar filtros criticos en hardware | Muy Alta |

---

## 10. Integracion con Camara Luxonis OAK-D-IoT-40

### 10.1 Especificaciones del Sensor

| Caracteristica | Valor |
|----------------|-------|
| Procesador | Intel Movidius Myriad X (VPU) |
| Camaras | 2x Mono (estereo) + 1x RGB |
| Resolucion depth | Hasta 1280x800 @ 30fps |
| Resolucion RGB | Hasta 4K @ 30fps |
| Rango de profundidad | 0.2m - 10m (estimado) |
| Campo de vision | ~71 grados horizontales |
| Interface | USB-C 3.0 |
| Consumo | ~1-2W |
| Inferencia neuronal | Hasta 4 TOPS (red neuronal en el chip) |

### 10.2 Pipeline Adaptado para OAK-D

Este repositorio procesa nubes ya guardadas; no incluye los programas de captura. Para usarlo con una camara OAK-D se necesita exportar la nube a `.npy` o `.ply` con el SDK `depthai` del fabricante:

1. Leer el mapa de profundidad en milimetros y los parametros intrinsecos.
2. Convertir cada pixel a (X, Y, Z) con el modelo pinhole del Tema 2.
3. Guardar el arreglo N x 3 en metros y cargarlo en el cuaderno.

### 10.3 Estado de la Integracion

La captura en linea y la ejecucion a bordo no estan validadas en este repositorio.

### 10.4 Mejoras Especificas para OAK-D

| Mejora | Descripcion | Impacto |
|--------|-------------|---------|
| Usar el VPU para inferencia | Cargar modelos de segmentacion en el Myriad X en vez de en la Raspberry | Potencialmente alto (sin medir) |
| Depth completion | Usar RGB para completar huecos en el mapa de profundidad | Alto - mejora calidad nube |
| Multi-modal features | Combinar FPFH con features de imagen del VPU | Alto - mejor precision |
| Temporal fusion | Promediar multiples frames en tiempo real para reducir ruido | Medio - reduce fluctuacion |
| ROI adaptive | Ajustar region de interes segun deteccion previa | Medio - reduce area de procesamiento |
| Color-based segmentation | Usar el RGB para refinar segmentacion geometrica | Medio - mejor separacion |
| Stereo matching mejorado | Configurar parametros de StereoDepth para el entorno | Bajo - mejora profundidad |
| Neural depth estimation | Usar redes de estimacion de profundidad en vez de estereo clasico | Alto - mejor precision a larga distancia |

### 10.5 Arquitectura del Robot con Este Proyecto

```
[OAK-D-IoT-40]
    |
    +-- RGB stream ---> [Modelo en VPU] ---> Detecciones 2D
    |
    +-- Depth stream ---> [StereoDepth] ---> Mapa de profundidad
    |
    +-- Ambos ---> [Conversion a nube de puntos] ---> [ProyectoVisionMaquina]
                                                        |
                                                        v
                                                   [Filtrado optimizado]
                                                        |
                                                        v
                                                   [Segmentacion]
                                                        |
                                                        v
                                                   [Reconocimiento del entorno]
                                                        |
                                                        v
                                                   [Accion del robot]
                                                   (navegar / manipular / reportar)
```

---

## 11. Conclusiones

Este proyecto demuestra la aplicacion integral de los conceptos fundamentales de Vision de Maquina en el dominio 3D:

1. **Adquisicion (Tema 2)**: La conversion de datos RGB-D a nubes de puntos es el primer paso para que un robot perciba su entorno en 3D. El modelo pinhole y la calibracion son fundamentales.

2. **Procesamiento clasico (Tema 3)**: Los filtros espaciales (lineales y no lineales) son esenciales para reducir el ruido inherente de los sensores de profundidad. El SOR y el filtro de mediana son los mas efectivos para datos reales.

3. **Analisis multiescala (Tema 4)**: El Voxel Grid permite trabajar a diferentes resoluciones, desde el detalle fino hasta la estructura global. La cadena morfologica combina morfologia con analisis multi-escala.

4. **Optimizacion (Tema 5)**: Los algoritmos evolutivos (NSGA-II) y la busqueda bayesiana encuentran automaticamente la mejor configuracion del pipeline, eliminando la necesidad de ajuste manual.

5. **Morfologia (Tema 8)**: Los operadores de apertura y cierre 3D eliminan ruido positivo y negativo, mejorando la calidad de la nube antes de la segmentacion.

6. **PCA y reduccion dimensional (Tema 10)**: Las normales y curvaturas se estiman con analisis de componentes principales. Los autovalores revelan la geometria local de la superficie.

7. **Caracteristicas locales (Tema 11)**: FPFH es el equivalente 3D de SIFT, codificando la geometria local en un descriptor robusto. RANSAC permite estimacion robusta de modelos geometricos.

8. **Segmentacion (Tema 12)**: La combinacion de multiples algoritmos (RANSAC para planos, DBSCAN para objetos, Clustering Euclidiano para separacion) permite un reconocimiento completo del entorno.

9. **Deteccion (Tema 13)**: Las bounding boxes 3D localizan y dimensionan los objetos, proporcionando la informacion necesaria para que un robot interactue con su entorno.

El proyecto esta disenado para ser extensible y ejecutarse en plataformas de bajo costo, demostrando que la Vision de Maquina aplicada a nubes de puntos es accesible para investigacion y desarrollo en robotica.

---

## 12. Referencias

1. R. Gonzalez & R. Woods. *Digital Image Processing*, 4th Edition. Pearson, 2018.
2. R. Szeliski. *Computer Vision: Algorithms and Applications* (2nd Edition). Springer, 2022.
3. D. Forsyth & J. Ponce. *Computer Vision: A Modern Approach*, 2nd Ed. Pearson, 2012.
4. C. Bishop. *Pattern Recognition and Machine Learning*. Springer, 2006.
5. I. Goodfellow, Y. Bengio & A. Courville. *Deep Learning*. MIT Press, 2016.
6. Z. C. Lipton, A. Smola & A. Zhang. *Dive into Deep Learning*. Cambridge University Press, 2023.
7. A. Rosebrock. *Deep Learning for Computer Vision with Python*.
8. Rusu, R.B. et al. "Fast Point Feature Histograms (FPFH)". 3DIMPVT, 2011.
9. Deb, K. et al. "A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II". IEEE TEC, 2002.
10. Open3D Documentation: https://www.open3d.org/docs/latest/
11. Luxonis OAK-D Documentation: https://docs.luxonis.com/
12. Point Cloud Library: https://pointclouds.org/

---

**Proyecto:** Optimizacion de la Deteccion de Objetos en Nubes de Puntos 3D  
**Materia:** Vision de Maquina (2019170)  
**Universidad:** Universidad Nacional de Colombia - Sede Bogota  
**Fecha:** Julio 2026
