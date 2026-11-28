# SpotV2Net: exploración de series de volatilidad

Repositorio histórico de preparación y exploración de series BTC, ETH y SOL. El nombre del repositorio identifica una línea de investigación; la rama predeterminada no contiene una implementación completa de una red SpotV2Net.

## Contenido y ramas

- [SpotV2Net_1m_.ipynb](SpotV2Net_1m_.ipynb), en `SP2N_min_g0`: carga y preparación de series por activo.
- `SV2N_min_g`: otra versión del notebook.
- `FV2` y `log_vol_wlt`: variantes de notebooks wavelet y volatilidad.

## Ejecución

Abrir el notebook de la rama elegida en Colab, montar Drive y adaptar las rutas `1mbtc.parquet`, `1meth.parquet` y `1msol.parquet`. Comprobar esquema, frecuencia y orden temporal antes de ejecutar los bloques de preparación. Las dependencias básicas son NumPy, pandas, PyArrow, Matplotlib, Seaborn y requests.

## Desarrollo relacionado

La documentación y las implementaciones más recientes de estimación espectral y modelos recurrentes están en [fourier](https://github.com/Miguithub/fourier) y [Wavelets](https://github.com/Miguithub/Wavelets).

Esta actualización documenta el alcance real de las ramas y conserva los notebooks históricos. No se atribuyen resultados de una arquitectura que no está implementada en esta rama.

## Verificación de esta publicación

[Informe estático por archivo](docs/validation.json). Valida estructura y sintaxis; no sustituye la ejecución con datos ni la evaluación de los modelos.
