import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import variables

CARPETA = Path(__file__).resolve().parent
USO = "Uso: python inferencia.py <csv de entrada> <csv de salida>"


class ErrorDeEntrada(Exception):
    pass


def filas(mascara):
    numeros = (np.flatnonzero(mascara.to_numpy()) + 2).tolist()
    texto = ", ".join(map(str, numeros[:10]))
    return texto + (f" y {len(numeros) - 10} más" if len(numeros) > 10 else "")


def leer_entrada(ruta, columnas):
    if not ruta.is_file():
        raise ErrorDeEntrada(f"no existe el archivo de entrada: {ruta}")
    try:
        datos = pd.read_csv(ruta)
    except pd.errors.EmptyDataError:
        raise ErrorDeEntrada(f"el archivo de entrada está vacío: {ruta}")
    except pd.errors.ParserError as error:
        raise ErrorDeEntrada(f"el archivo de entrada no es un CSV válido: {error}")
    if datos.empty:
        raise ErrorDeEntrada("el archivo de entrada no tiene filas para predecir")

    faltantes = [c for c in columnas if c not in datos.columns]
    if faltantes:
        raise ErrorDeEntrada("faltan columnas en el archivo de entrada: " + ", ".join(faltantes))

    for col in variables.COLS_MEDIDAS:
        convertida = pd.to_numeric(datos[col], errors="coerce")
        invalidas = datos[col].notna() & convertida.isna()
        if invalidas.any():
            raise ErrorDeEntrada(f"la columna {col} tiene valores no numéricos (filas {filas(invalidas)})")
        datos[col] = convertida

    fechas = pd.to_datetime(datos["Date"], format="%Y-%m-%d", errors="coerce")
    if fechas.isna().any():
        raise ErrorDeEntrada(f"la columna Date tiene fechas faltantes o con un formato distinto de "
                             f"AAAA-MM-DD (filas {filas(fechas.isna())})")
    return datos


def avisar_valores_desconocidos(datos):
    controles = [("Location", set(variables.COORDENADAS)), ("RainToday", {"Yes", "No"})]
    controles += [(col, set(variables.ORDEN_RUMBOS)) for col in variables.COLS_VIENTO]
    for col, admitidos in controles:
        desconocidos = datos[col].notna() & ~datos[col].isin(admitidos)
        if desconocidos.any():
            valores = ", ".join(sorted(datos.loc[desconocidos, col].astype(str).unique()))
            print(f"Aviso: {col} tiene valores desconocidos ({valores}) en las filas {filas(desconocidos)}. "
                  f"Se tratan como faltantes.", file=sys.stderr)


def main(argumentos):
    if len(argumentos) != 2:
        raise ErrorDeEntrada(USO)
    entrada, salida = Path(argumentos[0]), Path(argumentos[1])
    if not salida.parent.is_dir():
        raise ErrorDeEntrada(f"no existe la carpeta de salida: {salida.parent}")

    guardado = joblib.load(CARPETA / "modelo.joblib")
    pipeline, umbral = guardado["pipeline"], guardado["umbral"]
    columnas = list(pipeline.feature_names_in_)

    datos = leer_entrada(entrada, columnas)
    avisar_valores_desconocidos(datos)

    proba = pipeline.predict_proba(datos[columnas])[:, 1]
    datos["prob_lluvia"] = proba.round(4)
    datos["RainTomorrow_predicho"] = np.where(proba >= umbral, "Yes", "No")
    datos.to_csv(salida, index=False)

    lluvia = int((proba >= umbral).sum())
    print(f"{len(datos)} días procesados ({lluvia} con lluvia predicha, umbral {umbral:.4f}). "
          f"Predicciones guardadas en {salida}")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except ErrorDeEntrada as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
