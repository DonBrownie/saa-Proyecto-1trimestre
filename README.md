# 🎵 Análisis de datos de las canciones más populares de Spotify (2000-2019)

## 📌 Descripción del proyecto

Este proyecto consiste en realizar un **Análisis Exploratorio de Datos (EDA)** sobre un conjunto de datos que contiene información de 2.000 canciones populares de Spotify.

El objetivo principal es analizar las características musicales de las canciones, estudiar sus distribuciones y relaciones, realizar un proceso de limpieza y transformación de datos y explorar qué variables pueden influir en la popularidad de una canción en Spotify.

Además, se desarrolla un modelo de aprendizaje automático de tipo **regresión** para intentar predecir la popularidad de las canciones a partir de sus características.

## 🎯 Objetivos

- Explorar y comprender el conjunto de datos.
- Identificar y eliminar registros duplicados.
- Analizar los tipos de variables y sus distribuciones.
- Detectar y tratar valores ausentes (*missing values*).
- Codificar las variables categóricas para su utilización en modelos.
- Analizar la asimetría, curtosis y posibles valores atípicos (*outliers*).
- Estudiar las correlaciones entre las características musicales y la popularidad.
- Crear nuevas variables mediante ingeniería de características (*Feature Engineering*).
- Aplicar técnicas de normalización y estandarización.
- Entrenar un modelo de regresión y analizar la importancia de las variables.

## 📂 Dataset

El proyecto utiliza el archivo `songs_normalize.csv`, que contiene información sobre canciones de Spotify.

El conjunto de datos original contiene:

- **2.000 registros** (canciones).
- **18 columnas** (variables).

Entre las principales variables encontramos:

| Variable | Descripción |
|---|---|
| artist | Nombre del artista |
| song | Título de la canción |
| duration_ms | Duración en milisegundos |
| explicit | Indica si contiene lenguaje explícito |
| year | Año de lanzamiento |
| popularity | Popularidad en Spotify (variable objetivo) |
| danceability | Capacidad de la canción para bailar |
| energy | Intensidad y actividad musical |
| key | Tonalidad musical |
| loudness | Volumen medio en decibelios |
| mode | Modo musical (mayor o menor) |
| speechiness | Presencia de palabra hablada |
| acousticness | Nivel de carácter acústico |
| instrumentalness | Probabilidad de que sea instrumental |
| liveness | Probabilidad de grabación en directo |
| valence | Positividad musical |
| tempo | Velocidad en pulsaciones por minuto |
| genre | Género musical |

## 🛠️ Tecnologías y librerías utilizadas

El proyecto se ha desarrollado utilizando Python en un entorno Jupyter Notebook / Google Colab.

Las principales librerías utilizadas son:

- **NumPy:** operaciones numéricas y manipulación de datos.
- **Pandas:** carga, limpieza y tratamiento de datos.
- **Matplotlib:** representación gráfica de los resultados.
- **Seaborn:** visualización estadística.
- **Scikit-learn:** preprocesamiento de datos y construcción del modelo de regresión.

## 🔍 Desarrollo del proyecto

El análisis se divide en las siguientes fases:

### 1. Extracción y limpieza de datos
- Carga del archivo CSV.
- Inspección inicial del conjunto de datos.
- Identificación de tipos de variables.
- Detección y eliminación de registros duplicados.

Se detectaron **59 filas duplicadas**, que fueron eliminadas, obteniendo un conjunto de 1.941 canciones.

### 2. Análisis de variables
- Identificación de variables predictoras y variable objetivo.
- Clasificación de variables numéricas, categóricas e identificadores.
- Análisis estadístico descriptivo.
- Representación gráfica de las principales variables.

Se plantea un problema de regresión, ya que la variable objetivo `popularity` es numérica.

### 3. Tratamiento de valores ausentes (Missing Values)
Se simularon valores ausentes de forma aleatoria en el 5 % de los registros de las siguientes variables:

- danceability
- tempo
- loudness
- acousticness
- genre

Para tratarlos se utilizaron dos estrategias:

- **Media:** para las variables numéricas.
- **Moda:** para la variable categórica `genre`.

Posteriormente, se compararon las distribuciones originales con las obtenidas después de la imputación.

### 4. Codificación de variables categóricas
Se transformaron las variables categóricas para facilitar su utilización en modelos de Machine Learning.

- Conversión de `explicit` a valores binarios (0 y 1).
- Codificación de los géneros mediante variables dummy, teniendo en cuenta que una canción puede pertenecer a varios géneros.
- Codificación de la variable `key` mediante One-Hot Encoding.
- Eliminación de las columnas identificadoras `artist` y `song` del conjunto destinado al modelado.

### 5. Análisis de distribuciones
Se estudiaron las distribuciones de las variables numéricas mediante:

- Histogramas.
- Curvas de densidad.
- Skewness (asimetría).
- Kurtosis (curtosis).

Se analizaron especialmente las variables con distribuciones asimétricas y aquellas que presentan colas largas.

### 6. Detección de valores atípicos (Outliers)
Se utilizaron diagramas de caja (*boxplots*) para identificar posibles valores extremos en las variables numéricas y estudiar su distribución.

### 7. Análisis de correlaciones
Se calculó la matriz de correlación de Pearson para estudiar las relaciones entre las características musicales y la popularidad.

Se prestó especial atención a las correlaciones de cada variable con `popularity`.

### 8. Ingeniería de características (Feature Engineering)
Se crearon nuevas variables para aportar información adicional al análisis:

- `duration_min`: duración de la canción expresada en minutos.
- `dance_energy`: combinación de danceability y energy.
- `energy_valence_diff`: diferencia entre energía y positividad musical.
- `acoustic_instrumental`: suma de acousticness e instrumentalness.
- `explicit_num`: conversión de la variable explicit a formato numérico.

### 9. Normalización y estandarización
Se aplicaron diferentes técnicas de transformación:

- Transformación logarítmica `log(1+x)` para variables con asimetría positiva elevada.
- **StandardScaler:** estandarización de las variables.
- **MinMaxScaler:** normalización de las variables entre 0 y 1.

Se realizó una división de los datos en entrenamiento y validación, utilizando un 80 % para entrenamiento y un 20 % para validación.

### 10. Importancia de las variables y modelo de regresión
Se entrenó un modelo `DecisionTreeRegressor` con los siguientes parámetros:

- Criterio: `squared_error`.
- Profundidad máxima: 3.
- Estado aleatorio: 42.

Para evaluar el modelo se utilizaron tres métricas:

- MAE (Mean Absolute Error).
- RMSE (Root Mean Squared Error).
- R² (Coeficiente de determinación).

Entre las variables con mayor importancia en el árbol de decisión destacan:

1. `genre_Dance_Electronic`
2. `year`
3. `duration_ms`
4. `acousticness`
5. `liveness`
6. `loudness`
7. `speechiness`

Estos resultados permiten identificar las variables utilizadas por el árbol para realizar sus predicciones, aunque no implican necesariamente una relación causal con la popularidad.

## 🚀 Cómo ejecutar el proyecto

El proyecto puede ejecutarse utilizando Google Colab o Jupyter Notebook.

**1. Clonar el repositorio**

```bash
git clone URL_DEL_REPOSITORIO
```

**2. Acceder a la carpeta del proyecto**

```bash
cd NOMBRE_DEL_REPOSITORIO
```

**3. Instalar las dependencias**

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

**4. Abrir el notebook**

Abrir el archivo `proyectoSaa.ipynb` desde Jupyter Notebook o subirlo a Google Colab.

**5. Cargar el dataset**

El proyecto necesita el archivo `songs_normalize.csv`. En Google Colab, se puede cargar mediante el selector de archivos que incorpora el propio notebook.

**6. Ejecutar el notebook**

Ejecutar las celdas en orden para reproducir todas las fases del análisis.

## 📁 Estructura del repositorio

```text
proyecto-spotify/
│
├── proyectoSaa.ipynb
├── songs_normalize.csv
└── README.md
```

## 👨‍💻 Autor

**Rodrigo Montoya Pastor**

---
