# Housing Price Regression — Comparacion de Modelos ML

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![Status](https://img.shields.io/badge/Status-Completado-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
![ML](https://img.shields.io/badge/Task-Regression-orange)

## Descripcion

Comparacion sistematica de 6 modelos de regresion para la prediccion de precios de vivienda. 
El proyecto implementa un pipeline completo de ciencia de datos: carga, preprocesamiento, 
entrenamiento con validacion cruzada, evaluacion y visualizacion.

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

| Modelo | R2 | RMSE | MAE |
|---|---|---|---|
| Gradient Boosting | XX | XX | XX |
| Random Forest | XX | XX | XX |
| Ridge | XX | XX | XX |

### Comparacion de modelos
![Comparacion](outputs/model_comparison.png)

### Importancia de variables
![Features](outputs/feature_importance_gradient_boosting.png)

## Estructura del proyecto

housing-price-regression/
├── src/
│   ├── main.py           # Pipeline principal
│   ├── data_loader.py    # Carga de datos
│   ├── preprocessing.py  # Limpieza y escalado
│   ├── models.py         # Entrenamiento y CV
│   └── evaluate.py       # Metricas y graficas
├── data/
├── outputs/
├── models/
└── notebooks/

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
[![Fiverr](https://img.shields.io/badge/Fiverr-Contrátame-1DBF73?logo=fiverr)](https://www.fiverr.com/TU_USUARIO)