# Housing Price Regression — Comparacion de Modelos ML

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![Status](https://img.shields.io/badge/Status-Completado-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
![ML](https://img.shields.io/badge/Task-Regression-orange)

## Descripcion

Comparacion sistematica de 6 modelos de regresion para la prediccion de precios de vivienda en California.
El proyecto implementa un pipeline completo de ciencia de datos: carga, preprocesamiento,
entrenamiento con validacion cruzada (k=5), evaluacion y visualizacion.

## Modelos evaluados

| Modelo | Tipo |
|---|---|
| Linear Regression | Estadistico clasico |
| Ridge | Regularizacion L2 |
| Lasso | Regularizacion L1 |
| ElasticNet | Regularizacion combinada |
| Random Forest | Ensamble - Bagging |
| Gradient Boosting | Ensamble - Boosting |

## Resultados

| Modelo | R2 Test | RMSE | MAE | CV R2 |
|---|---|---|---|---|
| **Random Forest** | **0.7844** | **0.4465** | **0.2977** | **0.7687** |
| Gradient Boosting | 0.7634 | 0.4678 | 0.3323 | 0.7489 |
| Linear Regression | 0.6013 | 0.6073 | 0.4594 | 0.5634 |
| Ridge | 0.6012 | 0.6073 | 0.4594 | 0.5634 |
| ElasticNet | 0.4871 | 0.6887 | 0.5335 | 0.4627 |
| Lasso | 0.4414 | 0.7188 | 0.5599 | 0.4190 |

**Mejor modelo: Random Forest** con R2 = 0.78, explicando el 78% de la varianza en precios.

### Comparacion de modelos
![Comparacion](outputs/model_comparison.png)

### Importancia de variables
![Features](outputs/feature_importance_gradient_boosting.png)

## Analisis Exploratorio

El notebook `notebooks/analisis_exploratorio.ipynb` incluye:
- Distribucion del precio y transformacion logaritmica
- Matriz de correlacion entre variables
- Relacion de features clave vs precio
- Distribucion geografica de precios e ingresos
- Analisis de outliers por variable

## Estructura del proyecto
housing-price-regression/
├── src/
│   ├── main.py           # Pipeline principal
│   ├── data_loader.py    # Carga de datos
│   ├── preprocessing.py  # Limpieza y escalado
│   ├── models.py         # Entrenamiento y CV
│   └── evaluate.py       # Metricas y graficas
├── notebooks/
│   └── analisis_exploratorio.ipynb
├── data/
├── outputs/
├── models/
└── requirements.txt

## Reproducir

```bash
git clone https://github.com/eider043/housing-price-regression.git
cd housing-price-regression
pip install -r requirements.txt
cd src
python main.py
```

## Autor
**Eider** — Cientifico de Datos y Estadistico  
[![Fiverr](https://img.shields.io/badge/Fiverr-Contrátame-1DBF73?logo=fiverr)](https://www.fiverr.com/datadriveneider)