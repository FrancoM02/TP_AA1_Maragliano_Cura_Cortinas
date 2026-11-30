# Predicción de lluvia en Australia – contenedor de inferencia

Este contenedor predice, para cada día de un CSV, si al día siguiente va a llover
(`RainTomorrow`). Usa el modelo elegido en el notebook (ítem 8): **LightGBM optimizado**,
con el **umbral 0,3131** elegido en validación. **No entrena**: el modelo ya viene
entrenado dentro de `modelo.joblib`.

## Requisitos previos

- Docker instalado y en ejecución (en Windows y macOS, Docker Desktop abierto).
- Ejecutar los comandos desde esta carpeta (`docker/`).

## Archivos

| Archivo | Qué es |
|---|---|
| `Dockerfile` | La receta para construir la imagen |
| `requirements.txt` | Bibliotecas de la inferencia, con las mismas versiones del entrenamiento (la consigna lo escribe `requeriments.txt`; se usa el nombre convencional de pip, el mismo que usa la cátedra) |
| `inferencia.py` | Lee el CSV de entrada, valida los datos, aplica el pipeline y escribe las predicciones |
| `variables.py` | La función `crear_variables` y sus tablas (rumbos y coordenadas), exportadas desde el notebook |
| `modelo.joblib` | El pipeline entrenado (`crear_variables` + LightGBM) y el umbral |
| `nuevos.csv` | Diez días de ejemplo para probar (tomados del período de prueba, sin la respuesta). No entra a la imagen |

La imagen parte de `python:3.11-slim`, instala `libgomp1` (la biblioteca OpenMP que necesita
LightGBM) y las bibliotecas de `requirements.txt`, y copia solo `inferencia.py`,
`variables.py` y `modelo.joblib`.

## Construir la imagen

```bash
docker build -t lluvia-aus:v1 .
```

## Correr el contenedor

Los datos se pasan montando una carpeta de la computadora con `-v` (acá, la carpeta
actual, que dentro del contenedor se llama `/datos`). El contenedor recibe dos argumentos:
el CSV de entrada y el CSV de salida, con rutas dentro de la carpeta montada.

En PowerShell (Windows):

```powershell
docker run --rm -v "${PWD}:/datos" lluvia-aus:v1 /datos/nuevos.csv /datos/predicciones.csv
```

En Linux o macOS:

```bash
docker run --rm -v "$(pwd):/datos" lluvia-aus:v1 /datos/nuevos.csv /datos/predicciones.csv
```

En Git Bash (Windows), Git Bash convierte las rutas que empiezan con `/` en rutas de
Windows (`/datos/nuevos.csv` pasaría a ser `C:/Program Files/Git/datos/nuevos.csv`). Hay que
desactivar esa conversión y pasar la carpeta actual con formato de Windows:

```bash
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W):/datos" lluvia-aus:v1 /datos/nuevos.csv /datos/predicciones.csv
```

Al terminar aparece `predicciones.csv` en la carpeta actual, y el contenedor muestra un
resumen:

```
10 días procesados (3 con lluvia predicha, umbral 0.3131). Predicciones guardadas en /datos/predicciones.csv
```

En Linux el archivo de salida queda a nombre de root. Para que quede a nombre del usuario,
agregar `--user "$(id -u):$(id -g)"` después de `--rm`.

Para predecir otros días, copiar el CSV a la carpeta montada y cambiar los nombres en el
comando. No hace falta volver a construir la imagen.

## Formato de la entrada

Un CSV con encabezado y una fila por día y estación, con estas 22 columnas (el orden no
importa y puede haber columnas de más, que se ignoran):

| Columna | Valores admitidos |
|---|---|
| `Date` | Fecha con formato `AAAA-MM-DD` (por ejemplo `2017-03-16`). Obligatoria |
| `Location` | Una de las 49 estaciones del dataset: Adelaide, Albany, Albury, AliceSprings, BadgerysCreek, Ballarat, Bendigo, Brisbane, Cairns, Canberra, Cobar, CoffsHarbour, Dartmoor, Darwin, GoldCoast, Hobart, Katherine, Launceston, Melbourne, MelbourneAirport, Mildura, Moree, MountGambier, MountGinini, Newcastle, Nhil, NorahHead, NorfolkIsland, Nuriootpa, PearceRAAF, Penrith, Perth, PerthAirport, Portland, Richmond, Sale, SalmonGums, Sydney, SydneyAirport, Townsville, Tuggeranong, Uluru, WaggaWagga, Walpole, Watsonia, Williamtown, Witchcliffe, Wollongong, Woomera |
| `MinTemp`, `MaxTemp`, `Temp9am`, `Temp3pm` | Temperaturas en °C |
| `Rainfall`, `Evaporation` | Milímetros |
| `Sunshine` | Horas de sol |
| `WindGustSpeed`, `WindSpeed9am`, `WindSpeed3pm` | Velocidad del viento en km/h |
| `Humidity9am`, `Humidity3pm` | Humedad relativa en % |
| `Pressure9am`, `Pressure3pm` | Presión en hPa |
| `Cloud9am`, `Cloud3pm` | Nubosidad en octavos (0 a 8) |
| `WindGustDir`, `WindDir9am`, `WindDir3pm` | Uno de los 16 rumbos: N, NNE, NE, ENE, E, ESE, SE, SSE, S, SSW, SW, WSW, W, WNW, NW, NNW |
| `RainToday` | `Yes` o `No` |

Las columnas numéricas pueden tener celdas vacías: el modelo maneja los faltantes. Ejemplo
de una fila (`nuevos.csv`):

```
Date,Location,MinTemp,MaxTemp,Rainfall,Evaporation,Sunshine,WindGustSpeed,WindSpeed9am,WindSpeed3pm,Humidity9am,Humidity3pm,Pressure9am,Pressure3pm,Cloud9am,Cloud3pm,Temp9am,Temp3pm,WindGustDir,WindDir9am,WindDir3pm,RainToday
2017-03-16,Darwin,25.8,32.9,9.4,3.2,9.7,34.0,1.0,21.0,86.7,71.2,1008.8,1005.2,4.0,2.0,28.9,32.0,WNW,,WNW,Yes
```

## Formato de la salida

El mismo CSV de entrada con dos columnas más:

- `prob_lluvia`: probabilidad estimada de que llueva al día siguiente (más de 1 mm), con 4
  decimales.
- `RainTomorrow_predicho`: `Yes` si la probabilidad es mayor o igual que el umbral 0,3131;
  `No` si no.

El umbral es bajo porque se eligió para maximizar el F1 de la clase "llueve" en un dataset
donde solo el 22 % de los días llueve. Con ese umbral, en el período de prueba (2016–2017) el
modelo detecta el 72 % de los días de lluvia, y cuando predice lluvia acierta el 63 % de las
veces.

## Errores

Si los datos no son válidos, el contenedor termina sin predecir y muestra un mensaje que
empieza con `Error:`. Los números de fila se refieren a las líneas del CSV (la línea 1 es el
encabezado).

| Problema | Mensaje |
|---|---|
| Faltan argumentos | `Uso: python inferencia.py <csv de entrada> <csv de salida>` |
| El archivo no existe | `no existe el archivo de entrada: …` |
| Archivo vacío o sin filas | `el archivo de entrada está vacío` / `no tiene filas para predecir` |
| Faltan columnas | `faltan columnas en el archivo de entrada: Humidity3pm, …` |
| Texto en una columna numérica | `la columna MinTemp tiene valores no numéricos (filas 3)` |
| Fecha faltante o con otro formato | `la columna Date tiene fechas faltantes o con un formato distinto de AAAA-MM-DD (filas 3)` |

Si `Location`, una dirección del viento o `RainToday` traen un valor desconocido (por
ejemplo, una estación que no está en el dataset), el contenedor **avisa** con un mensaje
que empieza con `Aviso:` y predice igual, tratando ese valor como faltante. Para una estación
nueva conviene agregar sus coordenadas en el notebook y volver a generar el modelo.
