# Odyssey Robotic Navigation

**Percepción con cómputo adaptativo según el mecanismo del robot: reconstrucción bioinspirada de obstáculos y navegación por optimización distribuida en terrenos de hospital, montaña y escaleras**

Jorge Nicolás Garzón Acevedo · Universidad Nacional de Colombia, Sede Bogotá · Diciembre de 2026

**[Abrir el visor 3D interactivo](https://nicolas-eule.github.io/Odyssey-Robotic-Navigation/)** · [Código](navegacion_adaptativa/) · [Datos de los experimentos](resultados/) · [Proyecto base de visión de máquina](ProyectoVisionMaquina/)

![Tres misiones en el visor: un cuadrúpedo en un pasillo de hospital, un robot de ruedas en montaña y un robot de orugas junto a unas escaleras](figuras/fig1_visor.png)

*Figura 1. Las tres familias de terreno. La línea negra es la ruta con el mapa verdadero; la naranja, la que planea el robot; los puntos azules, la nube que decidió medir. Imágenes del visor.*

---

## Resumen

Un robot que atiende una emergencia debe avanzar rápido sin caerse, y su computador es limitado. Procesar siempre una nube de puntos densa gasta recursos donde el piso es obvio; mirar solo con una cámara falla donde hay un hoyo o un escalón. Este trabajo estudia una política intermedia: el robot avanza con la cámara y mide profundidad (LiDAR o visión estéreo) solo donde la cámara no basta para saber si **su mecanismo** puede pasar.

El sistema combina un criterio de duda relativo a los límites del mecanismo, cinco niveles de cómputo, reconstrucción de obstáculos con metaheurísticas y refinamiento de la trayectoria con optimización distribuida en red. Se evaluó en simulación con cinco clases de robot (ruedas, orugas, bípedo, cuadrúpedo y hexápodo), tres familias de terreno y 33 600 misiones.

**Lo que funcionó.** La política adaptativa completó 87,0 % de las misiones, sin diferencia detectable con la percepción densa (87,1 %), y midió 96 % menos puntos que la mejor política fija. Con ruedas, el robot de márgenes más estrechos, tuvo la tasa más alta, aunque su ventaja sobre 1200 rayos fijos no es concluyente. En la reconstrucción, el algoritmo genético obtuvo el mejor ajuste a partir de 1000 evaluaciones. En las trayectorias, ADMM de consenso quedó a 1,2 % del óptimo de referencia; promediar óptimos locales, a 42 %.

**Lo que no funcionó como se esperaba.** Reconstruir obstáculos no mejoró la navegación. Al quitar ese paso, una política fija de 1200 rayos completa 89,2 % con 10 % menos operaciones totales que la adaptativa, y es 13 % más rápida. La adaptativa solo ahorra cómputo total si procesar un fotograma cuesta menos de unas 1,7 Mop. Tampoco se detectó una ventaja del criterio de mecanismo frente a un umbral único. Medir menos puntos y calcular menos resultaron ser dos objetivos distintos.

**Palabras clave:** transitabilidad, percepción activa, nubes de puntos, algoritmos genéticos, optimización distribuida, ADMM, robots con patas.

---

## 1. Introducción

Un robot lleva un medicamento por un pasillo con camillas mal puestas. Otro sube por una ladera con rocas y baches a buscar a una persona atrapada. Ambos tienen prisa, y ambos enfrentan la misma pregunta varias veces por segundo: *¿puedo pisar ahí?*

La respuesta depende de tres cosas. Del terreno, claro. También del robot: un escalón de 12 cm detiene unas ruedas de 5 cm de escalón máximo y no significa nada para un cuadrúpedo que supera 22 cm. Y de cuánto se ha mirado: una cámara ve que hay un borde, pero con una sola imagen no sabe si mide 4 o 12 cm.

Medir con LiDAR o visión estéreo resuelve la duda a cambio de cómputo. La pregunta de este trabajo es cuándo vale la pena pagarlo:

> ¿Puede un robot conservar la tasa de éxito de una percepción densa si solo calcula donde el terreno es ambiguo para su propio mecanismo?

**Qué aporta este repositorio**

1. Un criterio de duda **relativo al mecanismo** y su ablación: el mismo terreno activa o no la medición según los límites de cada robot.
2. Una comparación pareada de ocho políticas de percepción en 14 400 misiones y de 16 variantes en otras 19 200, incluidas una línea base de *costmap* 2D y una cota superior con el mapa verdadero.
3. Una comparación de algoritmos bioinspirados (genético, evolución diferencial, enjambre de partículas y CMA-ES) contra búsqueda aleatoria, búsqueda local y un ajuste geométrico sin optimización.
4. Una comparación de consenso, gradiente distribuido (DGD), DIGing, EXTRA y ADMM sobre el mismo problema de trayectoria, con distintas topologías y pérdida de enlaces.
5. Un visor 3D que ejecuta en el navegador el mismo algoritmo de los experimentos.

Los resultados negativos se reportan igual que los positivos, porque cambian lo que conviene implementar (sección 6).

---

## 2. Cómo se navega hoy

**Navegación con mapas de costo.** Nav2, el sistema de navegación de ROS 2, coordina planificadores y controladores con árboles de comportamiento [1]; sus mantenedores revisan los algoritmos disponibles en [2]. Uno de sus controladores usa MPPI, que muestrea trayectorias y las promedia según su costo [3]. En su configuración más común, el mapa de costo dice si una celda está ocupada, no si *este* robot puede superarla.

**Mapas de elevación y transitabilidad.** Para terreno irregular se usan mapas de altura, hoy acelerados en GPU [4]. Las revisiones recientes separan dos tareas que suelen confundirse: segmentar el suelo casi no depende de la plataforma, pero estimar qué es transitable sí depende de su movilidad [5]. Otra revisión compara cómo se cuantifica el riesgo a lo largo de una ruta [6].

**Locomoción perceptiva aprendida.** Los avances más visibles en robots con patas vienen del aprendizaje por refuerzo. Miki et al. fusionan percepción externa y propia, y completaron una caminata alpina en un tiempo similar al recomendado para personas [7]. Cheng et al. y Wang et al. logran *parkour* con una cámara de profundidad [8, 9]. Estas políticas son más capaces que cualquier controlador de este repositorio. Procesan la profundidad a tasa fija.

**Cómputo adaptativo.** Es la línea más cercana a este trabajo:

| Trabajo | Qué adapta | Según qué | Resultado reportado por sus autores |
|---|---|---|---|
| E-Navi [10] | Resolución y frecuencia del mapa en drones | Complejidad del entorno y CPU disponible | Hasta 53,9 % menos carga |
| CADENCE [11] | Ancho de una red de profundidad en drones | Política aprendida junto con el movimiento | 75,0 % menos energía |
| pNav [12] | Frecuencias de CPU y GPU, detección | Localidad y tiempo a colisión | 38,1 % menos potencia |
| TAPAS [13] | Cuadros por segundo y procesador asignado | Entropía de la escena | Hasta 76 % menos energía |
| **Este trabajo** | Puntos medidos y esfuerzo de reconstrucción | **Margen del mecanismo frente al terreno** | 96 % menos puntos medidos; cómputo total similar |

Las cifras no son comparables entre filas: miden cosas distintas en plataformas distintas. Los cuatro trabajos previos ajustan el cómputo según el *entorno*. Aquí se ajusta según la *relación entre el entorno y el mecanismo*. En la búsqueda hecha para este artículo no apareció otro trabajo con ese criterio, pero no fue una revisión sistemática.

**Optimización distribuida.** El consenso promedia estados entre vecinos [14]; el método de subgradiente distribuido le suma un paso de gradiente local [15]. EXTRA [16] y DIGing [17] corrigen su error residual con paso constante. Shorinwa et al. revisan estas familias y ADMM para sistemas multirrobot [18].

**Ajuste de primitivas.** Representar un obstáculo con pocos parámetros se ha resuelto con métodos probabilísticos sobre supercuádricas [19] y con cómputo evolutivo sobre nubes parciales y ruidosas [20]. Baronti et al. encuentran que el algoritmo de las abejas rinde de forma comparable a RANSAC y mejor que un algoritmo evolutivo [21].

---

## 3. Planteamiento

El terreno es una malla de alturas $h(x,y)$ con celdas de 10 cm. Un robot con mecanismo $m$ tiene límites de escalón $s_m$, pendiente $\theta_m$ y rugosidad $r_m$, y una huella circular $D_m$. La **exigencia** de una celda es

$$\rho_m(c)=\max\left(\frac{s(c)}{s_m},\ \frac{\theta(c)}{\theta_m},\ \frac{r(c)}{r_m}\right)$$

donde $\theta$ es la inclinación del plano ajustado a la huella, $r$ la desviación estándar respecto a ese plano y $s$ el mayor salto entre celdas vecinas una vez descontado el plano. Si $\rho_m(c)\le 1$, el robot puede pisar ahí.

El robot no conoce $h$. Dispone de una estimación $\hat\rho_m$ que mejora con el cómputo $n$ invertido. Se busca

$$\min_{\pi}\ \sum_k n_k \quad\text{sujeto a llegar a la meta con } \rho_m\le 1 \text{ en toda la ruta}$$

donde la política $\pi$ decide cuánto medir en cada ciclo $k$.

---

## 4. Método

```mermaid
flowchart LR
    A[Cámara<br/>C0] --> B[Ruta A*<br/>tentativa]
    B --> C{¿Hay celdas<br/>dudosas para<br/>este mecanismo?}
    C -->|No| F[Refinar trayectoria<br/>en red]
    C -->|Sí| D[Medir profundidad<br/>ahí, un nivel más]
    D --> E[Depurar mapa y<br/>reconstruir obstáculos]
    E --> B
    F --> G[Avanzar 0,5 m]
    G --> A
    style A fill:#f2f3f2,stroke:#17191a,color:#17191a
    style B fill:#ffffff,stroke:#17191a,color:#17191a
    style C fill:#17191a,stroke:#17191a,color:#ffffff
    style D fill:#c2410c,stroke:#c2410c,color:#ffffff
    style E fill:#ffffff,stroke:#17191a,color:#17191a
    style F fill:#ffffff,stroke:#17191a,color:#17191a
    style G fill:#f2f3f2,stroke:#17191a,color:#17191a
```

### 4.1 Robots y terrenos

| Mecanismo | Radio de huella | Escalón máx. | Pendiente máx. | Rugosidad máx. | Velocidad |
|---|---|---|---|---|---|
| Ruedas | 0,35 m | 0,05 m | 15° | 0,035 m | 1,2 m/s |
| Orugas | 0,35 m | 0,15 m | 35° | 0,090 m | 0,8 m/s |
| Bípedo | 0,25 m | 0,16 m | 33° | 0,060 m | 0,9 m/s |
| Cuadrúpedo | 0,35 m | 0,22 m | 35° | 0,110 m | 1,1 m/s |
| Hexápodo | 0,40 m | 0,18 m | 34° | 0,130 m | 0,5 m/s |

Son valores representativos de cada clase, elegidos como supuestos de diseño. No corresponden a la ficha técnica de un producto.

Cada terreno mide 20 m de largo y se genera con una semilla y una dificultad de 0 a 100 %:

- **Pasillo de hospital** (4 m de ancho): camillas, sillas de ruedas, carros, señales, portasueros, personas quietas y canaletas de cables. Con la dificultad aumentan los objetos y se corren hacia el centro.
- **Montaña** (8 m): ondulación, rocas y hoyos que crecen en número y tamaño.
- **Escaleras** (5 m): de 3 a 8 peldaños de 10 a 18 cm. Hay una rampa lateral de 10° hasta 75 % de dificultad; desde ahí desaparece.

### 4.2 Sensores

- **Cámara (C0).** Detecta discontinuidades del relieve con error de escala lognormal (σ = 0,5). Pasa por alto 8 % de los parches con relieve y da falsa alarma en 2 % de los planos. No ve la pendiente. Es un **modelo estadístico**, no una imagen procesada.
- **LiDAR.** Rayos trazados sobre el terreno, con oclusión. Alcance de 8 m, ruido de 1,5 cm y 0,3 % de puntos erróneos.
- **Visión estéreo.** Igual, con alcance de 5 m, ruido $\sigma=0{,}002+0{,}0035z^2$ m y 2 % de correspondencias erróneas.

### 4.3 Niveles de cómputo

| Nivel | Rayos | Población | Generaciones | Puntos por objeto |
|---|---|---|---|---|
| C0 | 0 (solo cámara) | – | – | – |
| C1 | 150 | 12 | 8 | 40 |
| C2 | 400 | 16 | 15 | 60 |
| C3 | 1200 | 24 | 25 | 100 |
| C4 | 4000 | 32 | 30 | 150 |

### 4.4 Duda relativa al mecanismo

La cámara sugiere un relieve $\hat s_{cam}(c)$ sin escala confiable. Una celda del corredor inmediato (24 celdas de ruta) es dudosa si no se ha medido y $\hat s_{cam}(c) > 0{,}35\,s_m$. El factor sale del error de la cámara: con σ = 0,5, un relieve real en el límite aparece por debajo de $0{,}35\,s_m$ solo en 1,8 % de los casos. También es dudosa si la cámara no la ha visto, si el robot ya está inclinado más de 40 % de su límite, o si está medida con $0{,}8<\hat\rho\le1$ y pocos puntos.

Mientras queden celdas dudosas, el robot sube un nivel y dirige los nuevos rayos hacia ellas. Al avanzar vuelve a C0.

### 4.5 Depuración y reconstrucción de obstáculos

La nube se reduce a una altura por celda. Los puntos aislados que contradicen a sus vecinos se descartan. Las celdas vacías se rellenan con las medidas a menos de 20 cm. El residuo respecto al plano local se agrupa, y a cada grupo se le ajusta una primitiva de siete parámetros $(c_x,c_y,a,b,\psi,H,p)$:

$$z(u,v)=H\left(1-\left|\tfrac{u}{a}\right|^p-\left|\tfrac{v}{b}\right|^p\right)^{1/p}$$

Con $p=2$ describe una roca, con $p=8$ casi una caja, y con $H<0$ un hoyo. La aptitud es el error cuadrático truncado sobre el objeto **y sobre el suelo visto a su alrededor**, más un término que penaliza el tamaño. Las celdas ocultas que cubre la primitiva completan el mapa. Un objeto ya ajustado solo se recalcula si creció más de 25 %.

### 4.6 Trayectoria por optimización distribuida

A\* da una ruta global sobre el costo de transitabilidad. Sus primeros 4 m se convierten en 16 puntos $x\in\mathbb{R}^{32}$ que refina una red de $N$ nodos. Los nodos pueden ser procesadores del robot, varios robots o sensores fijos. Cada nodo $i$ conoce solo el costo de su zona, y ninguno conoce el costo total:

$$\min_x\ \sum_{i=1}^{N} f_i(x),\qquad f_i(x)=\sum_k w_i(p_k)\,\Phi(p_k)+\frac{1}{N}\Big(\mu_L\sum_k\|p_{k+1}-p_k\|^2+\mu_C\sum_k\|p_{k+1}-2p_k+p_{k-1}\|^2\Big)$$

Aquí $\Phi$ es el costo de transitabilidad suavizado y $w_i$ una partición de la unidad ($\sum_i w_i=1$). Con pesos de Metropolis $W$ sobre el grafo, los métodos comparados son:

| Método | Iteración | Envíos por iteración |
|---|---|---|
| Consenso de óptimos locales | cada nodo minimiza $f_i$; luego $x_i\leftarrow\sum_j W_{ij}x_j$ | 1 (solo en la segunda mitad) |
| DGD [15] | $x_i\leftarrow\sum_j W_{ij}x_j-\alpha\nabla f_i(x_i)$ | 1 |
| DIGing [17] | DGD con $y_i\leftarrow\sum_j W_{ij}y_j+\Delta\nabla f_i$ en lugar del gradiente | 2 |
| EXTRA [16] | $x^{k+2}=(I+W)x^{k+1}-\tfrac{I+W}{2}x^k-\alpha\Delta\nabla f$ | 1 |
| ADMM de consenso [18] | paso primal con 3 gradientes locales, paso dual sobre el desacuerdo | 1 |
| MPPI [3] | 64 trayectorias muestreadas, centralizado (referencia) | 0 |

Si la trayectoria refinada toca una celda bloqueada o sin verificar, el robot sigue la ruta A\*. El problema no es convexo: las garantías de convergencia de estos métodos aplican al caso convexo, y aquí solo describen un refinamiento local.

### 4.7 Resultado de una misión y costo de cómputo

En cada paso de 10 cm se evalúa $\rho_m$ sobre el terreno **verdadero**. Si supera 1,10, la misión termina en atasco, caída o choque según el mecanismo y la causa. Si tras cuatro intentos no hay ruta, el robot se detiene.

El cómputo se mide en operaciones contadas, para que no dependa del equipo: 2 Mop por fotograma, 100 por punto, 25 por punto y candidato en el ajuste, 20 por celda de huella, 60 por nodo de A\* y 40 por punto de trayectoria. El tiempo de misión suma movimiento y cálculo a 100 Mop/s. La sección 5.3 muestra qué cambia con otra velocidad.

### 4.8 Protocolo

El algoritmo se ajustó con las semillas 0 a 99 y se evaluó con semillas desde 1000. Todas las variantes enfrentan los mismos terrenos. Las tasas de éxito se calculan sobre terrenos transitables, es decir, donde el planificador con el mapa verdadero llega. Las comparaciones usan McNemar exacto para el éxito y Wilcoxon para el cómputo, con corrección de Holm; los intervalos son de Wilson.

---

## 5. Resultados

### 5.1 Reconstrucción de obstáculos

![Calidad de la reconstrucción según las evaluaciones y según el número de vistas](figuras/fig5_reconstruccion.png)

*Figura 2. Izquierda: IoU de planta media en 3360 escenas (siete objetos, dos sensores, una o tres vistas, cuatro densidades, 30 repeticiones). Derecha: media de los cuatro algoritmos bioinspirados con 1000 evaluaciones.*

IoU de planta es el área compartida entre la huella verdadera y la reconstruida, sobre el área de su unión. Es la medida que importa para no pisar un obstáculo.

| Algoritmo | 100 eval. | 250 | 500 | 1000 | 2000 | Rango medio (1000) | Tiempo (1000) |
|---|---|---|---|---|---|---|---|
| **Genético** | 0,458 | 0,521 | 0,552 | **0,571** | **0,588** | **3,18** | 1,3 ms |
| CMA-ES | 0,456 | **0,535** | **0,559** | 0,554 | 0,543 | 3,38 | 9,6 ms¹ |
| Evolución diferencial | **0,469** | 0,532 | 0,549 | 0,546 | 0,544 | 3,48 | 1,3 ms |
| Enjambre de partículas | 0,424 | 0,472 | 0,494 | 0,499 | 0,503 | 4,04 | 1,2 ms |
| Búsqueda aleatoria | 0,410 | 0,448 | 0,476 | 0,497 | 0,518 | 4,25 | 2,5 ms¹ |
| Nelder-Mead desde la caja mínima | 0,451 | 0,452 | 0,453 | 0,453 | 0,453 | 4,58 | 10,5 ms¹ |
| Caja mínima, sin optimizar | 0,422 | – | – | – | – | 5,09 | – |

*¹ Escritos en Python puro; los otros se compilan. Sus tiempos no son comparables.*

- **El genético es el mejor con 1000 evaluaciones** (Wilcoxon-Holm, p < 0,001 contra cada uno), pero su ventaja sobre CMA-ES es pequeña: 0,018 de IoU. Con presupuestos de 100 a 250 convienen evolución diferencial y CMA-ES.
- **Optimizar más no siempre mejora.** CMA-ES y evolución diferencial bajan después de 500 evaluaciones: encuentran formas con mejor aptitud y peor parecido con el objeto. El límite está en lo que se ve, no en el optimizador.
- **Moverse aporta más que calcular.** Repartir los mismos rayos en tres vistas sube la IoU de planta de la camilla de 0,35 a 0,59. Llevar el genético de 500 a 2000 evaluaciones suma 0,04.
- **Los volúmenes son menos fieles que las huellas.** La IoU volumétrica con tres vistas va de 0,24 (carro) a 0,74 (roca), porque el sensor, a 0,6 m de altura, no ve la cara superior de los objetos altos.


### 5.2 Consenso contra gradiente distribuido

![Convergencia en un problema convexo, brecha según el tamaño de la red y brecha según la pérdida de enlaces](figuras/fig6_distribuida.png)

*Figura 3. Izquierda: problema cuadrático con óptimo conocido. Centro y derecha: mediana sobre 36 ventanas de trayectoria tras 200 iteraciones; 100 % es la ruta A\* inicial y 0 % un descenso centralizado largo.*

El caso convexo reproduce la teoría y sirve para verificar las implementaciones. DGD con paso constante se estanca en una vecindad del óptimo; DIGing, EXTRA y ADMM convergen linealmente. Promediar óptimos locales converge rápido, pero a un punto equivocado: el promedio de los óptimos no es el óptimo de la suma.

En trayectorias, con un anillo de 6 nodos:

| Método | Brecha mediana | Percentil 90 | Llega a 10 % | Iteraciones hasta 10 % | Escalares enviados |
|---|---|---|---|---|---|
| **ADMM de consenso** | **1,2 %** | 8,8 % | 92 % | 15 | 76 800 |
| EXTRA | 4,1 % | 18,1 % | 78 % | 34,5 | 76 800 |
| DGD | 5,1 % | 21,8 % | 78 % | 43,5 | 76 800 |
| DIGing | 8,9 % | 27,2 % | 56 % | 46,5 | 153 600 |
| MPPI (centralizado) | 10,0 % | 54,9 % | 50 % | 6 | 0 |
| Consenso de óptimos locales | 42,2 % | 64,9 % | 3 % | 14 | 38 400 |

- **ADMM es el mejor** frente a todos (Wilcoxon-Holm, p < 10⁻⁶), con dos salvedades: hace tres gradientes por iteración en vez de uno, y la referencia es un mínimo local.
- **DIGing queda detrás de DGD** porque solo es estable aquí con un paso tres veces menor. Su ventaja teórica no se alcanza a ver en 200 iteraciones.
- **La red importa más que los enlaces caídos.** Pasar de 3 a 24 nodos sube la brecha de DGD de 4 % a 19 %, y la de ADMM de 1,4 % a 5,2 %. Perder hasta la mitad de los enlaces en cada iteración casi no cambia el resultado, incluso con EXTRA, cuya garantía original supone una red fija.

### 5.3 Políticas de percepción

![Misiones completadas contra cómputo por metro en cada terreno](figuras/fig2_exito_vs_computo.png)

*Figura 4. Éxito contra cómputo en terrenos transitables, con intervalos de 95 %. Arriba a la izquierda es mejor. Los círculos vacíos son C2, C3 y C4 sin el paso de reconstrucción (sección 5.4).*

| Política | Éxito [IC 95 %] | Daño¹ | Se detiene sin necesidad | Mop por metro | Tiempo mediano |
|---|---|---|---|---|---|
| Costmap 2D | 17,3 % [15,4; 19,4] | 2,8 % | 79,9 % | 0,6 | 20,0 s² |
| C0, solo cámara | 77,8 % [75,5; 79,9] | 7,4 % | 14,8 % | 5,0 | 27,4 s |
| C1 | 78,9 % [76,6; 80,9] | 6,1 % | 15,1 % | 4,1 | 24,8 s |
| C2 | 81,6 % [79,5; 83,6] | 3,8 % | 14,6 % | 5,5 | 25,0 s |
| C3 | 87,8 % [86,0; 89,5] | 1,8 % | 10,4 % | 7,6 | 24,5 s |
| C4 | 87,1 % [85,2; 88,8] | 2,2 % | 10,6 % | 9,8 | 25,0 s |
| **Adaptativa** | **87,0 % [85,2; 88,7]** | 4,7 % | 8,3 % | **5,5** | 26,8 s |
| Mapa verdadero | 100 % (por definición) | 0 % | 0 % | 0,7 | 22,3 s |

*¹ Atasco, caída o choque. ² Solo cuenta los pocos terrenos fáciles que completa. n = 1381 terrenos.*

**Éxito similar con menos cómputo, si la política fija también reconstruye.** La diferencia de éxito con C4 es de −0,1 puntos (IC 95 % [−2,0; 1,8]) y con C3 de −0,8 ([−2,7; 1,1]). En los terrenos que ambas completan, la adaptativa usa 39 % menos operaciones que C4 y 24 % menos que C3. Supera en éxito a C0, C1 y C2 (p < 10⁻⁵). La sección 5.4 muestra que ese ahorro viene de la reconstrucción y desaparece sin ella.

**Más daño.** Falla de forma peligrosa el doble de veces que C4 (4,7 % contra 2,2 %) y a cambio se detiene menos sin necesidad. De los 136 episodios registrados en todos los terrenos, 73 ocurrieron en montaña y 52 en escaleras. En una aplicación real ese intercambio puede no ser aceptable.

**Más tiempo si el computador es rápido.** Con 100 Mop/s, la misión adaptativa dura 12 % más que C4: el robot avanza con cautela sobre celdas que solo ha visto con la cámara. La relación se invierte al bajar la velocidad:

| Velocidad del computador (Mop/s) | 2 | 5 | 10 | 20 | 50 | 100 | 1000 |
|---|---|---|---|---|---|---|---|
| Adaptativa (s) | **79,8** | **47,9** | **36,8** | 31,5 | 28,1 | 27,0 | 26,0 |
| C3 (s) | 94,5 | 51,7 | 37,3 | **30,4** | **25,7** | **24,3** | 23,1 |
| C4 (s) | 114,7 | 62,4 | 42,3 | 32,9 | 27,0 | 24,5 | **22,7** |

*Tiempo mediano en los terrenos que las tres completan.*

![Misiones completadas según la dificultad para cada robot](figuras/fig3_exito_por_robot.png)

*Figura 5. Éxito por mecanismo y dificultad. Se omiten los puntos con menos de 20 terrenos transitables.*

**El mecanismo decide quién gana más.** Con ruedas, el robot de márgenes más estrechos, la adaptativa completa 77,4 % contra 69,5 % de C3 (p = 0,06) y 62,6 % de C4 (p = 0,001; McNemar sin corregir, análisis exploratorio). En hexápodo pierde: 83,3 % contra 90,0 %. A dificultad máxima, la percepción densa es mejor en conjunto (66,0 % contra 54,3 %).

**El terreno también.** En el hospital la adaptativa lidera (88,4 % contra 77,9 % de C4) porque la cámara reconoce bien los objetos altos. En montaña (83,0 % contra 89,5 %) y escaleras (90,5 % contra 94,0 %), donde importan hoyos y desniveles, conviene medir siempre más.

![Reparto de los niveles de cómputo por robot y terreno](figuras/fig4_niveles_por_robot.png)

*Figura 6. Nivel más alto usado en cada ciclo por la política adaptativa. El 82 % de los ciclos se resuelve solo con la cámara.*

El reparto muestra el criterio en acción: en montaña, las ruedas miden profundidad en 36 % de los ciclos y el cuadrúpedo en 18 %, cada uno en sus terrenos transitables. Que el reparto cambie no implica que ayude: la ablación de la sección 5.4 no encontró una ventaja.

**La línea base.** El *costmap* 2D emula un barrido plano a 20 cm del piso. En el hospital completa 52,7 %; en montaña y escaleras casi nada, porque toma cualquier subida por una pared. Es una implementación propia y simplificada, y representa la configuración básica, no todo lo que Nav2 puede hacer. La comparación justa con la práctica actual en terreno irregular es una política fija sin reconstrucción, equivalente a un mapa de elevación a tasa constante.

**Terrenos imposibles.** En los 419 terrenos donde el planificador no llega ni con el mapa verdadero, lo correcto es detenerse. La adaptativa lo hizo en 67,1 %, C4 en 65,9 % y C0 en 85,0 %. El resto terminó en daño o cruzó por tramos cercanos al límite.

### 5.4 Qué pieza aporta qué

Cada variante cambia una sola pieza, sobre 930 terrenos transitables (20 semillas).

| Variante | Éxito | Daño | Operaciones² | Tiempo² | p (Holm)³ |
|---|---|---|---|---|---|
| **Adaptativa completa** | 87,2 % | 4,7 % | 1,00 | 1,00 | – |
| Sin dirigir los rayos | 86,7 % | 3,7 % | 1,13 | 0,99 | 1,00 |
| Sin reconstrucción | 89,4 % | 5,1 % | 1,00 | 1,00 | 0,16 |
| Umbral único, sin criterio de mecanismo | 88,0 % | 4,7 % | 1,01 | 0,98 | 1,00 |
| Visión estéreo en lugar de LiDAR | 69,8 % | 5,1 % | 1,00 | 1,01 | < 0,001 |
| C2 fija sin reconstrucción | 87,0 % | 3,7 % | 0,82 | 0,89 | 1,00 |
| **C3 fija sin reconstrucción** | **89,2 %** | **2,9 %** | **0,90** | **0,87** | 0,98 |
| C4 fija sin reconstrucción | 87,2 % | 3,2 % | 1,03 | 0,87 | 1,00 |

*² Razón mediana respecto a la adaptativa en los terrenos que ambas completan. ³ Diferencia de éxito con la adaptativa.*

**La reconstrucción no mejora la navegación.** Quitarla no cambia el éxito de forma detectable, y a las políticas fijas les baja el cómputo por metro: 38 % a C4 y 29 % a C3. El planificador ya evita lo que el sensor ve; completar la cara oculta del objeto rara vez cambia la ruta. Usar evolución diferencial (86,3 %) o PSO (86,7 %) en lugar del genético tampoco cambia el resultado.

**Sin ese paso, la política fija C3 es la mejor referencia:** igual éxito, menos daño, 10 % menos operaciones y 13 % más rápida que la adaptativa.

**La adaptativa mide mucho menos.** Usa una mediana de 1900 rayos por misión, contra 45 600 de C3. Pero cada fotograma de cámara cuesta 2 Mop en este modelo, y eso domina su cómputo. La conclusión depende de ese supuesto:

| Costo por fotograma (Mop) | 0,1 | 0,5 | 1 | 1,5 | **2** | 5 | 20 |
|---|---|---|---|---|---|---|---|
| Adaptativa / C3 sin reconstrucción | 0,33 | 0,48 | 0,69 | 0,90 | **1,11** | 2,35 | 8,20 |

*Razón mediana de operaciones. Menos de 1 favorece a la adaptativa.*

**El criterio de mecanismo reparte distinto, pero no gana.** Con el umbral único de las ruedas, el cuadrúpedo mide profundidad en 20,6 % de los ciclos en vez de 14,8 %. Esas mediciones extra cuestan entre 1 y 2 % más operaciones y no cambian el éxito.

**El método de trayectoria casi no afecta la misión.** Con A\* solo, consenso, DGD, DIGing, EXTRA o ADMM, el éxito queda entre 86,6 % y 87,5 %. La red refina una ruta que A\* ya dejó en buen lugar. MPPI baja a 80,3 % (p < 0,001). Las diferencias de la sección 5.2 importan cuando ningún nodo tiene el mapa completo, que es un caso que estas misiones no prueban.

**El sensor sí importa.** Con visión estéreo el éxito cae 17 puntos: su ruido crece con el cuadrado de la distancia.

### 5.5 ¿Están bien elegidos los niveles?

![Frente de NSGA-III y niveles C1 a C4](figuras/fig7_niveles_nsga3.png)

*Figura 7. Configuraciones halladas por NSGA-III [22], evaluadas en 45 escenas nuevas.*

NSGA-III buscó configuraciones que redujeran a la vez el terreno peligroso no detectado, el terreno libre bloqueado y las operaciones. Los cuatro niveles fijados a mano quedaron **dominados**. Con 2487 rayos, 20 individuos y 2 generaciones se iguala el error de C4 (22,9 % contra 22,8 %) con 3,2 veces menos operaciones. El optimizador llegó por su cuenta a la misma conclusión que las ablaciones: conviene gastar en puntos, no en generaciones. Los experimentos de este artículo usan los niveles originales; repetirlos con los del frente es trabajo pendiente.


---

## 6. Discusión

### 6.1 Qué usar en una emergencia

Con estos datos, si el robot lleva LiDAR y puede tenerlo encendido, conviene una política fija de unos 1200 rayos sin reconstrucción: está entre las más rápidas y falla menos que la adaptativa. La adaptativa conviene cuando lo escaso es **medir**: un sensor que consume mucha energía, un enlace de poco ancho de banda, varios robots cuyos LiDAR se interfieren, o un robot de ruedas con márgenes estrechos (78,1 % contra 69,5 % de C3 sin reconstrucción, p = 0,10: indicio, no prueba). También conviene si la cámara ya se procesa para otra tarea, porque entonces su costo no se paga dos veces.

En terreno de dificultad máxima, la percepción densa gana. Una regla razonable es usar la adaptativa en trayecto conocido y pasar a densa cuando la fracción de celdas dudosas se mantenga alta. Esa regla no se probó aquí.

### 6.2 Qué aportan los algoritmos bioinspirados

Aportan una descripción compacta: siete números en lugar de cientos de puntos, con mejor forma que un ajuste geométrico directo. Sirve para reconocer un objeto, comunicarlo a otro robot o manipularlo. No sirvió para decidir por dónde pasar, al menos con obstáculos aislados y un sensor que se acerca a ellos.

También sirvieron fuera de línea. NSGA-III encontró niveles mejores que los elegidos a mano, y ese cómputo se paga una sola vez.

### 6.3 Hacia robots con menos recursos

1. **Separar tres costos.** Medir, procesar y moverse no se reducen juntos. Una política que ahorra 96 % de las mediciones puede gastar más cómputo y tardar más.
2. **Dirigir los rayos.** Apuntar a las celdas dudosas ahorra 13 % de las operaciones frente a barrer todo el frente, sin cambio detectable en el éxito.
3. **Moverse para ver.** Cambiar de punto de vista mejora la reconstrucción más que cuadruplicar las evaluaciones.
4. **Compartir gradientes, no conclusiones.** Si varios robots o sensores ven partes distintas de una zona, promediar sus rutas da un resultado malo. ADMM o EXTRA, con la misma red y mensajes del mismo tamaño, se acercan al óptimo conjunto.

---

## 7. Limitaciones

- **Todo es simulación.** No hay validación con un robot ni con sensores reales. La sección con datos reales es la del [proyecto base](ProyectoVisionMaquina/), que no usa estos algoritmos.
- **La cámara es un modelo de error.** Sus parámetros son supuestos. Con una cámara peor, la política adaptativa perdería más.
- **Contar operaciones no es medir energía.** Una red neuronal para la cámara costaría mucho más que los 2 Mop asignados y, según la tabla de la sección 5.4, dejaría a la adaptativa en clara desventaja de cómputo.
- **Terreno 2.5D y estático.** No hay mesas por debajo, personas caminando, barro ni vegetación.
- **Movimiento cuasiestático.** Un robot con patas real elige dónde pisar y se recupera de tropiezos; aquí se resume en límites geométricos, así que los resultados de bípedo, cuadrúpedo y hexápodo son conservadores.
- **Primitivas simples.** Un objeto por grupo y sin partes huecas. La altura de lo que supera al sensor (0,6 m) no se puede observar.
- **La optimización distribuida se simula en un solo proceso,** con comunicación síncrona y sin retardos.

El paso siguiente es repetir la comparación con un robot real en un pasillo y en un tramo exterior, midiendo energía y tiempo a bordo.

---

## 8. Usar el repositorio

**Visor.** Abre `docs/index.html` con doble clic. Es un solo archivo y funciona sin conexión.

**Experimentos.** Requieren Python 3.10 o superior:

```bash
pip install -r requirements.txt
python ejemplo.py --escena montana --dificultad 45 --robot ruedas --semilla 3

python experimentos/exp_reconstruccion.py   # A: algoritmos bioinspirados
python experimentos/exp_distribuida.py      # B: consenso y gradiente distribuido
python experimentos/exp_misiones.py         # C: políticas y variantes
python experimentos/exp_niveles.py          # D: frente NSGA-III
python experimentos/analisis.py             # tablas, pruebas y figuras
pytest pruebas                              # la prueba de paridad necesita Node
```

El experimento C tarda cerca de una hora en dos núcleos; los demás, pocos minutos.

```
navegacion_adaptativa/   nucleo.py (sensores, mapa, ajuste, A*, optimización en red)
                         mision.py (ciclo de la misión) · nsga3.py
experimentos/            un programa por experimento y analisis.py
resultados/              datos crudos en CSV y resumen.txt con todas las pruebas
figuras/                 figuras de este artículo
visor/                   fuente del visor (robots.js: modelos 3D); construir.sh genera docs/index.html
docs/                    visor listo para GitHub Pages
pruebas/                 pruebas del núcleo y paridad Python-JavaScript
ProyectoVisionMaquina/   proyecto base: filtrado, segmentación y reconstrucción
```

`visor/nucleo.js` es una traducción de `nucleo.py` y `mision.py` con el mismo generador aleatorio. La prueba de paridad corre 120 misiones en ambos lenguajes y exige el mismo resultado.

---

## 9. Relación con el proyecto base

Este trabajo extiende el proyecto de la asignatura Visión de Máquina (2019170), que construye el flujo de filtrado, segmentación y reconstrucción de nubes de puntos, y optimiza sus parámetros con NSGA-III. Al retomarlo se corrigió un error: la optimización de la sección 10 del cuaderno recortaba todos los puntos y devolvía un índice de calidad de 0 en los cuatro algoritmos. La [documentación del proyecto base](ProyectoVisionMaquina/README.md) y el cuaderno explican el cambio.

---

## Referencias

1. S. Macenski, F. Martín, R. White y J. Ginés Clavero. [The Marathon 2: A Navigation System](https://arxiv.org/abs/2003.00368). IROS, 2020.
2. S. Macenski, T. Moore, D. Lu, A. Merzlyakov y M. Ferguson. [From the Desks of ROS Maintainers: A Survey of Modern & Capable Mobile Robotics Algorithms in ROS 2](https://arxiv.org/abs/2307.15236). *Robotics and Autonomous Systems*, 2023.
3. G. Williams, P. Drews, B. Goldfain, J. M. Rehg y E. A. Theodorou. [Information Theoretic Model Predictive Control](https://arxiv.org/abs/1707.02342). arXiv:1707.02342.
4. T. Miki, L. Wellhausen, R. Grandia, F. Jenelten, T. Homberger y M. Hutter. [Elevation Mapping for Locomotion and Navigation using GPU](https://arxiv.org/abs/2204.12876). 2022.
5. H. Lim, M. Oh, S. Lee, S. Ahn y H. Myung. [Similar but Different: A Survey of Ground Segmentation and Traversability Estimation for Terrestrial Robots](https://arxiv.org/abs/2312.16839). 2023.
6. M. Benrabah, C. Orou Mousse, E. Randriamiarintsoa, R. Chapuis y R. Aufrère. [A Review on Traversability Risk Assessments for Autonomous Ground Vehicles](https://pmc.ncbi.nlm.nih.gov/articles/PMC10976233). *Sensors*, 24(6), 1909, 2024.
7. T. Miki, J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun y M. Hutter. [Learning robust perceptive locomotion for quadrupedal robots in the wild](https://arxiv.org/abs/2201.08117). *Science Robotics*, 7(62), 2022.
8. X. Cheng, K. Shi, A. Agarwal y D. Pathak. [Extreme Parkour with Legged Robots](https://arxiv.org/abs/2309.14341). 2023.
9. L. Wang, K. Yao, Y. Liu, W. Qin, J. Wu, Z. Sun y Q. Zhu. [PUMA: Perception-driven Unified Foothold Prior for Mobility Augmented Quadruped Parkour](https://arxiv.org/abs/2601.15995). 2026.
10. B. Li, Z. Jin, S. Zhao, J. Liao, T. Liu, H. Liu, Y. Zhang y K. Huang. [E-Navi: Environmental Adaptive Navigation for UAVs on Resource Constrained Platforms](https://arxiv.org/abs/2512.14046). 2025.
11. T. K. Johnsen y M. Levorato. [CADENCE: Context-Adaptive Depth Estimation for Navigation and Computational Efficiency](https://arxiv.org/abs/2604.07286). 2026.
12. L. Liu, W. Shi y K. G. Shin. [Power-Efficient Autonomous Mobile Robots](https://arxiv.org/abs/2511.20467). 2025.
13. A. Vyas, V. Kodumagulla, Z. Taufique, P. Liljeberg y A. Kanduri. [TAPAS: Throughput-adaptive Perception for Autonomous Systems](https://arxiv.org/abs/2607.17317). 2026.
14. R. Olfati-Saber, J. A. Fax y R. M. Murray. [Consensus and Cooperation in Networked Multi-Agent Systems](https://murray.cds.caltech.edu/Consensus_and_Cooperation_in_Networked_Multi-Agent_Systems). *Proceedings of the IEEE*, 95(1), 215–233, 2007.
15. A. Nedić y A. Ozdaglar. [Distributed Subgradient Methods for Multi-Agent Optimization](https://experts.illinois.edu/en/publications/distributed-subgradient-methods-for-multi-agent-optimization/). *IEEE Transactions on Automatic Control*, 54(1), 48–61, 2009.
16. W. Shi, Q. Ling, G. Wu y W. Yin. [EXTRA: An Exact First-Order Algorithm for Decentralized Consensus Optimization](https://arxiv.org/abs/1404.6264). arXiv:1404.6264.
17. A. Nedić, A. Olshevsky y W. Shi. [Achieving Geometric Convergence for Distributed Optimization over Time-Varying Graphs](https://arxiv.org/abs/1607.03218). arXiv:1607.03218.
18. O. Shorinwa, T. Halsted, J. Yu y M. Schwager. [Distributed Optimization Methods for Multi-Robot Systems: Part II — A Survey](https://arxiv.org/abs/2301.11361). *IEEE Robotics & Automation Magazine*, 31(3), 154–169, 2024.
19. W. Liu, Y. Wu, S. Ruan y G. S. Chirikjian. [Robust and Accurate Superquadric Recovery: a Probabilistic Approach](https://arxiv.org/abs/2111.14517). CVPR, 2022.
20. J. F. Liénard. [Fitting 3D Shapes from Partial and Noisy Point Clouds with Evolutionary Computing](https://arxiv.org/abs/1901.06722). 2019.
21. L. Baronti, M. Alston, N. Mavrakis, A. M. Ghalamzan E. y M. Castellani. [Primitive Shape Fitting in Point Clouds Using the Bees Algorithm](https://www.mdpi.com/2076-3417/9/23/5198). *Applied Sciences*, 9(23), 5198, 2019.
22. K. Deb y H. Jain. [An Evolutionary Many-Objective Optimization Algorithm Using Reference-Point-Based Nondominated Sorting Approach, Part I](https://researchr.org/publication/DebJ14). *IEEE Transactions on Evolutionary Computation*, 18(4), 577–601, 2014.
23. N. Hansen. [The CMA Evolution Strategy: A Tutorial](https://arxiv.org/abs/1604.00772). arXiv:1604.00772.
