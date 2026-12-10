# SpotV2Net: preparación y volatilidad de BTC, ETH y SOL

> EN: Data preparation and volatility exploration for BTC, ETH and SOL at 1-minute and 1-second frequency; includes the full pre-experimental volatility study (113M prices, GARCH persistence, structural breaks).

Repositorio de la etapa 2025 de la línea de volatilidad: carga y preparación de series por activo, primeras estimaciones Fourier de volatilidad spot y variantes con wavelets. También contiene el análisis preexperimental de volatilidad que funciona como punto de partida de los experimentos posteriores.

**Pregunta:** ¿qué representación de la volatilidad intradía de criptoactivos sirve como insumo para una red de pronóstico de volatilidad spot?

## Resultado clave: volatilidad base de BTCUSDT a 1 s ([`docs/volatilidad_base/`](docs/volatilidad_base/README.md))

| Horizonte | Retornos cero | Curtosis excedente | GARCH ρ mediana | ACF(1) del residuo |
|---:|---:|---:|---:|---:|
| 1 s | 45,3 % | 726,8 | 0,99966 | 0,120 |
| 10 s | 18,4 % | 98,6 | ≈ 1 | 0,097 |
| 15 s | 14,0 % | 94,7 | ≈ 1 | 0,079 |

- La firma de volatilidad (RV 1 s / RV 15 s) es 0,72: el ruido de microestructura sesga la medición a 1 s.
- GARCH normal obtuvo menor QLIKE que GARCH-t y GJR-t en los 8 meses diagnósticos.
- Se proponen 27 regímenes de varianza, de los cuales 16 resisten la sensibilidad a la penalización. Los rechazos de estabilidad de la varianza crecen del 1,1 % al 37,9 % al pasar de ventanas de 7 a 90 días.

**Stack:** Python · pandas · NumPy · PyArrow · arch · statsmodels · Matplotlib

## Proceso

| Fecha (edición) | Etapa |
|---|---|
| ago-2025 | `SpotV2Net_1m_.ipynb` (rama `SV2N_min_g`): carga de series BTC, ETH y SOL a 1 min |
| sep–oct 2025 | Estimador Fourier (Mancino-Mariotti-Toscano) y versiones a 1 s, que continúan en [fourier](https://github.com/Miguithub/fourier) |
| ene-2026 | Ramas `log_vol_wlt` y `FV2`: proxy de volatilidad wavelet a 10 y 15 s sin leakage (`shift(1)`) y volatilidad Fourier por niveles de frecuencia, que continúan en [Wavelets](https://github.com/Miguithub/Wavelets) |
| 1-dic-2026 | Volatilidad base sobre 113 M de precios (abr-2023 → oct-2026) |

## Estructura

| Archivo | Función |
|---|---|
| `SpotV2Net_1m_.ipynb` | Carga y preparación de series por activo (rama `SP2N_min_g0`) |
| `docs/volatilidad_base/` | Copia del análisis preexperimental (versión canónica en [fourier](https://github.com/Miguithub/fourier/tree/main/docs/volatilidad_base)) |

## Ramas

| Rama | Contenido |
|---|---|
| `main` | Esta presentación y la volatilidad base |
| `SP2N_min_g0` | Notebook de preparación a 1 min |
| `SV2N_min_g` | Versión original del notebook (ago-2025) |
| `log_vol_wlt` | Volatilidad wavelet a 10 y 15 s, sin leakage |
| `FV2` | Volatilidad Fourier por niveles de frecuencia agregados |

## Reproducir

1. Abrir el notebook de la rama elegida en Colab y adaptar las rutas `1mbtc.parquet`, `1meth.parquet` y `1msol.parquet`.
2. `pip install -r requirements.txt`.
3. Comprobar esquema, frecuencia y orden temporal antes de ejecutar los bloques de preparación.
