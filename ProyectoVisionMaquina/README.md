# Proyecto base: optimización del procesamiento de Nubes de Puntos para la Percepción de Robots

**AUTOR:** Nicolas Garzón Acevedo

Este proyecto construye el flujo completo que permite a un robot pasar de una **nube de puntos cruda** -la salida sin estructura de un sensor 3D a una representación **depurada y organizada** del entorno, sobre la cual puede reconocer objetos y navegar. Su aporte central es una capa de **optimización con algoritmos genéticos** que ajusta automáticamente los parámetros de cada etapa, de modo que el sistema se adapta a los datos en lugar de depender de calibración manual.

---

## 1. Visión general del proyecto

El sistema toma nubes de puntos de dos tipos de sensor (escáner láser y cámara de profundidad), las depura, segmenta y describe con técnicas de visión de máquina, y reconstruye tanto los objetos como el entorno completo. Sobre cada etapa aplica optimización evolutiva.

```mermaid
flowchart LR
    A[Nube de puntos<br/>cruda] --> B[Filtrado<br/>depuracion]
    B --> C[Segmentacion<br/>objetos y planos]
    C --> D[Caracteristicas<br/>descriptores]
    D --> E[Reconstruccion<br/>superficies 3D]
    E --> F[Salida:<br/>objetos + entorno<br/>navegable]

    OPT[Algoritmos geneticos<br/>NSGA-III] -.optimizan.-> B
    OPT -.optimizan.-> C
    OPT -.optimizan.-> E

    style A fill:#b0bec5,stroke:#37474f,stroke-width:2px,color:#1a1a1a
    style F fill:#66bb6a,stroke:#2e7d32,stroke-width:2px,color:#1a1a1a
    style OPT fill:#ffb74d,stroke:#e65100,stroke-width:3px,color:#1a1a1a
```

Las líneas punteadas indican que el bloque de optimización no forma parte del flujo de datos, sino que ajusta los parámetros de las etapas que atraviesa la nube.

---

## 2. Flujo de procesamiento detallado

Cada etapa corresponde a un tema de la asignatura y se implementa en un módulo propio.

```mermaid
flowchart TD
    subgraph ENTRADA
        S1[Escaner laser<br/>Bunny, Armadillo]
        S2[Camara de profundidad<br/>Sala, pasillo]
    end

    S1 --> F0[Nube de puntos N x 3]
    S2 --> F0

    subgraph FILTRADO [Filtrado - Tema 3]
        F1[Recorte por rango<br/>umbralizacion]
        F2[Voxel grid<br/>filtro paso-bajo]
        F3[Filtro estadistico<br/>elimina atipicos]
        F1 --> F2 --> F3
    end

    subgraph SEGMENTACION [Segmentacion - Temas 11, 12, 14]
        G1[RANSAC<br/>extrae planos]
        G2[Clustering por densidad<br/>aisla objetos]
        G1 --> G2
    end

    subgraph DESCRIPCION [Caracteristicas - Temas 10, 11]
        H1[PCA<br/>forma del objeto]
        H2[FPFH<br/>descriptor local]
    end

    subgraph RECONSTRUCCION [Reconstruccion]
        R1[Ball Pivoting<br/>objetos]
        R2[Alpha shape<br/>entorno navegable]
    end

    F0 --> FILTRADO
    FILTRADO --> SEGMENTACION
    SEGMENTACION --> DESCRIPCION
    DESCRIPCION --> RECONSTRUCCION
    RECONSTRUCCION --> OUT[Entorno 3D<br/>+ mapa de navegacion 2D]

    style ENTRADA fill:#64b5f6,stroke:#1565c0,stroke-width:2px,color:#1a1a1a
    style OUT fill:#66bb6a,stroke:#2e7d32,stroke-width:2px,color:#1a1a1a
```

---

## 3. Cómo los algoritmos genéticos optimizan el procesamiento

### 3.1 El problema: parámetros que compiten

Cada etapa tiene parámetros que interactúan entre sí, y los objetivos de calidad **compiten**: filtrar más reduce el tiempo de cómputo pero puede destruir estructura; filtrar menos preserva detalle pero degrada la segmentación. No existe una única solución óptima, sino un conjunto de compromisos.

```mermaid
flowchart LR
    subgraph PARAMETROS [7 hiperparametros a ajustar]
        P1[voxel_size]
        P2[z_min, z_max]
        P3[std_ratio, k_sor]
        P4[tolerancia]
        P5[min_puntos]
    end

    PARAMETROS --> PIPE[Pipeline de<br/>procesamiento]

    PIPE --> O1[Objetivo 1<br/>MAXIMIZAR<br/>calidad segmentacion]
    PIPE --> O2[Objetivo 2<br/>MINIMIZAR<br/>tiempo de computo]
    PIPE --> O3[Objetivo 3<br/>MINIMIZAR<br/>perdida de estructura]

    O1 -.conflicto.- O2
    O2 -.conflicto.- O3

    style O1 fill:#66bb6a,stroke:#2e7d32,stroke-width:2px,color:#1a1a1a
    style O2 fill:#ef5350,stroke:#c62828,stroke-width:2px,color:#1a1a1a
    style O3 fill:#ef5350,stroke:#c62828,stroke-width:2px,color:#1a1a1a
```

### 3.2 El ciclo evolutivo

Un algoritmo genético mantiene una **población** de configuraciones y la hace **evolucionar**: evalúa cada configuración, conserva las mejores, y genera nuevas combinando y mutando las buenas. Generación tras generación, la población mejora.

```mermaid
flowchart TD
    INIT[Poblacion inicial<br/>configuraciones aleatorias] --> EVAL

    EVAL[Evaluar cada configuracion<br/>ejecutar el pipeline y medir<br/>los 3 objetivos] --> RANK

    RANK[Ordenar por frentes<br/>de dominancia de Pareto] --> CHECK{Se alcanzo<br/>el numero de<br/>generaciones?}

    CHECK -->|No| SELECT[Seleccionar los mejores<br/>por direcciones de referencia]
    SELECT --> CROSS[Cruce<br/>combinar dos padres]
    CROSS --> MUT[Mutacion<br/>variar un poco los valores]
    MUT --> EVAL

    CHECK -->|Si| OUT[Frente de Pareto final<br/>+ configuracion elegida]

    style INIT fill:#64b5f6,stroke:#1565c0,stroke-width:2px,color:#1a1a1a
    style OUT fill:#66bb6a,stroke:#2e7d32,stroke-width:2px,color:#1a1a1a
    style EVAL fill:#ffee58,stroke:#f9a825,stroke-width:2px,color:#1a1a1a
```

### 3.3 El frente de Pareto

Como los objetivos compiten, el resultado no es un punto sino un **frente de Pareto**: el conjunto de soluciones no dominadas, donde ninguna puede mejorar en un objetivo sin empeorar en otro. El optimizador entrega todo el frente, y de él se elige la solución de compromiso.

```mermaid
flowchart LR
    subgraph FRENTE [Frente de Pareto - soluciones no dominadas]
        direction TB
        A[Config A<br/>alta calidad<br/>lenta]
        B[Config B<br/>equilibrada<br/>ELEGIDA]
        C[Config C<br/>rapida<br/>menor calidad]
    end

    DOM[Configuraciones<br/>dominadas<br/>descartadas] -.peores en todo.-> FRENTE

    B --> APLICA[Se aplica al<br/>pipeline final]

    style B fill:#66bb6a,stroke:#2e7d32,stroke-width:3px,color:#1a1a1a
    style DOM fill:#90a4ae,stroke:#455a64,stroke-width:2px,color:#1a1a1a
```

### 3.4 Por qué NSGA-III y no NSGA-II

Con **tres o más objetivos**, el mecanismo de diversidad de NSGA-II (distancia de apilamiento) pierde eficacia, porque casi toda la población se vuelve no dominada y deja de discriminar. **NSGA-III** lo reemplaza por **direcciones de referencia** distribuidas de forma uniforme sobre el espacio de objetivos (método de Das-Dennis), que reparten las soluciones y mantienen el frente diverso.

```mermaid
flowchart TD
    subgraph N2 [NSGA-II con 3 objetivos]
        X1[Poblacion] --> X2[Distancia de apilamiento]
        X2 --> X3[Casi todo empatado<br/>pierde diversidad]
    end

    subgraph N3 [NSGA-III con 3 objetivos]
        Y1[Poblacion] --> Y2[Direcciones de referencia<br/>Das-Dennis]
        Y2 --> Y3[Frente diverso<br/>bien repartido]
    end

    style X3 fill:#ef5350,stroke:#c62828,stroke-width:2px,color:#1a1a1a
    style Y3 fill:#66bb6a,stroke:#2e7d32,stroke-width:2px,color:#1a1a1a
```

### 3.5 Qué está verificado y qué no

El cuaderno muestra que el índice de calidad mejora entre generaciones y que se obtiene un frente con varias soluciones. Cada optimizador se corre una sola vez, así que sus valores finales no permiten ordenarlos. La comparación con búsqueda aleatoria a igual presupuesto, con repeticiones y pruebas estadísticas, está en el experimento de reconstrucción del [artículo principal](../README.md#51-reconstrucción-de-obstáculos).

---

## 4. Dos aplicaciones del mismo procesamiento

El mismo flujo sirve para dos fines opuestos y complementarios, según se **retire** o se **conserve** el fondo.

```mermaid
flowchart TD
    NUBE[Nube de puntos<br/>del entorno] --> DEC{Objetivo}

    DEC -->|Reconocer objetos| A1[Retirar piso y paredes<br/>con RANSAC]
    A1 --> A2[Aislar y reconstruir<br/>cada objeto]
    A2 --> A3[Inventario de objetos]

    DEC -->|Navegar| B1[Conservar piso y paredes<br/>clasificar por normal]
    B1 --> B2[Reconstruir entorno<br/>coloreado por funcion]
    B2 --> B3[Mapa de ocupacion 2D<br/>para el robot]

    style A3 fill:#ba68c8,stroke:#6a1b9a,stroke-width:2px,color:#1a1a1a
    style B3 fill:#66bb6a,stroke:#2e7d32,stroke-width:2px,color:#1a1a1a
```

En el caso de navegación, el mapa de ocupación 2D resultante es el formato que consumen los planificadores de ruta como los del stack **ROS 2 Nav2**, lo que conecta el procesamiento de visión de máquina con la navegación autónoma de un robot (por ejemplo, en el pasillo de un hospital).

---

## 5. Estructura del repositorio

```
ProyectoVisionMaquina/
├── notebooks/          Notebook principal (se abre y ejecuta aqui)
├── modules/            Codigo fuente por funcion:
│   ├── point_filters.py         Filtros de depuracion
│   ├── point_segmentation.py    Segmentacion (RANSAC, clustering)
│   ├── point_features.py        Descriptores (PCA, FPFH)
│   ├── point_optimizer.py       Optimizadores (NSGA-II/III, PSO, bayesiano)
│   └── point_reconstruction.py  Reconstruccion de superficies y su optimizacion
├── datasets/           Nubes sin procesar / procesadas
├── results/            Salidas (figuras, configuraciones optimas)
├── docs/               Documentacion
├── download_datasets.py   Descarga opcional de datasets
├── requirements.txt    Dependencias
└── INSTRUCCIONES.txt   Guia de instalacion y ejecucion
```

---

## 6. Tecnologías utilizadas

| Librería | Uso en el proyecto |
|----------|--------------------|
| **NumPy** | Representación y operación vectorizada de las nubes de puntos |
| **SciPy** | Estructura k-d tree para búsqueda eficiente de vecinos |
| **Open3D** | Lectura de nubes, segmentación y reconstrucción 3D |
| **Matplotlib** | Gráficas estáticas y mapas de navegación 2D |
| **Plotly** | Visualizaciones 3D interactivas |
| **Jupyter** | Entorno del notebook |

Los algoritmos evolutivos (NSGA-II, NSGA-III, PSO y búsqueda bayesiana) son de **implementación propia** en NumPy.

---

## 7. Instalación y ejecución

Requisitos e instrucciones detalladas en `INSTRUCCIONES.txt`. En resumen:

```bash
# 1. Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate        # En Windows: venv\Scripts\activate

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Abrir el notebook
jupyter notebook notebooks/Proyecto_Vision_Maquina_UNAL.ipynb
```

Las celdas se ejecutan en orden. La primera ejecución requiere conexión a internet, ya que Open3D descarga las nubes de referencia y las guarda en caché.

---

## 8. Correspondencia con el temario

| Etapa del proyecto | Tema del curso |
|--------------------|----------------|
| Adquisición y carga de nubes | 1, 2 |
| Filtros lineales y no lineales | 3 |
| Análisis multiescala | 4 |
| Métricas de evaluación | 5, 7 |
| Morfología matemática en 3D | 8 |
| Reducción de dimensionalidad (PCA) | 10 |
| Descriptores locales (FPFH), RANSAC | 11 |
| Segmentación (clustering, umbralización) | 12 |
| Detección de objetos | 13 |
| Sustracción de fondo | 14 |
| Optimización de hiperparámetros | 5 |

---


Proyecto académico desarrollado para la Universidad Nacional de Colombia.
