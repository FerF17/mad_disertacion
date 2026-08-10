"""
Framework reproducible de predicción jerárquica de demanda con variables macro.

Integra indicadores macroeconómicos exógenos (FRED API) en modelos de
forecasting jerárquico end-to-end.

Dataset principal : M5 Walmart Dataset (Makridakis et al., 2022)
Modelos           : TFT (Lim et al., 2021), DeepAR (Salinas et al., 2020),
                    N-HiTS (Challu et al., 2023), LightGBM
Reconciliación    : MinT-OLS/WLS (Wickramasuriya et al., 2019)
Métrica objetivo  : WRMSSE (M5 Competition standard)
"""

__version__ = "0.1.0"
__author__ = "Disertación de Maestría en Ciencia de Datos"
