# Predicción de lluvia en Australia – contenedor de inferencia

Este contenedor predice, para cada día de un CSV, si al día siguiente va a llover
(`RainTomorrow`). Usa el modelo elegido en el notebook (LightGBM optimizado) con el umbral
elegido en validación. **No entrena**: el modelo ya viene entrenado en `modelo.joblib`.

## Archivos

| Archivo | Qué es |
|---|---|
| `Dockerfile` | La receta para construir la imagen |
| `requirements.txt` | Bibliotecas que necesita la inferencia |
| `inferencia.py` | Lee el CSV de entrada, arma las variables y escribe las predicciones |
| `modelo.joblib` | El modelo entrenado y el umbral (lo genera el notebook, ítem 9) |
| `nuevos.csv` | Diez días de ejemplo para probar (no entra a la imagen) |

## Construir la imagen

Desde esta carpeta (`docker/`):

```bash
docker build -t lluvia-aus:v1 .
```

## Correr el contenedor

Los datos se pasan montando una carpeta de la computadora con `-v`. El contenedor recibe dos
argumentos: el CSV de entrada y el CSV de salida, con rutas dentro de la carpeta montada.

En Linux, macOS o Git Bash:

```bash
docker run --rm -v "$(pwd):/datos" lluvia-aus:v1 /datos/nuevos.csv /datos/predicciones.csv
```

En PowerShell:

```powershell
docker run --rm -v "${PWD}:/datos" lluvia-aus:v1 /datos/nuevos.csv /datos/predicciones.csv
```

Al terminar aparece `predicciones.csv` en la carpeta actual.

## Formato de los datos

**Entrada:** un CSV con las columnas originales del dataset: `Date`, `Location`, `MinTemp`,
`MaxTemp`, `Rainfall`, `Evaporation`, `Sunshine`, `WindGustDir`, `WindGustSpeed`,
`WindDir9am`, `WindDir3pm`, `WindSpeed9am`, `WindSpeed3pm`, `Humidity9am`, `Humidity3pm`,
`Pressure9am`, `Pressure3pm`, `Cloud9am`, `Cloud3pm`, `Temp9am`, `Temp3pm` y `RainToday`.
Puede haber valores faltantes: el modelo los maneja.

**Salida:** el mismo CSV con dos columnas más:

- `prob_lluvia`: probabilidad de que llueva al día siguiente.
- `RainTomorrow_predicho`: `Yes` si la probabilidad supera el umbral elegido en
  validación, `No` si no.
