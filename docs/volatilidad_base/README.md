# Volatilidad base de BTCUSDT a 1 segundo (abr-2023 → oct-2026)

> EN: Pre-experimental volatility study of 113.2M one-second BTCUSDT prices: return distribution by horizon, monthly GARCH persistence, structural breaks and volatility signature.

**Análisis preexperimental** (1 de diciembre de 2026). Antes de modelar retornos o dirección, caracteriza la serie que usan los experimentos posteriores: cuántos ceros tiene, qué tan pesadas son sus colas, cuánto persiste la volatilidad y dónde cambia de régimen. Sus conclusiones fijan decisiones de diseño en los repos [fourier](https://github.com/Miguithub/fourier), [Wavelets](https://github.com/Miguithub/Wavelets) y [btc-direction-hf](https://github.com/Miguithub/btc-direction-hf).

**Pregunta:** ¿qué propiedades de la serie a 1 s condicionan la frecuencia de trabajo, los baselines y la evaluación de cualquier modelo de volatilidad o dirección?

![Panorama](figuras/01_panorama_completo.png)

## Datos

| Campo | Valor |
|---|---|
| Fuente | Binance spot BTCUSDT, velas de 1 s, UTC |
| Período | 1-abr-2023 → 31-oct-2026 |
| Filas | 113.184.000 (43 meses, 0 huecos, 0 timestamps duplicados) |
| Tamaño | 5,49 GB · SHA-256 `b7a6a9c9…5823be7` |
| Derivados | 43 Parquet mensuales con retornos a 1/5/10/15 s, σ GARCH y ρ por mes |

Los datos no se redistribuyen; se publican métricas, hash y procedimiento.

## Resultados clave

### 1. Distribución de retornos por horizonte (`summary.csv`)

| Horizonte | n | Ceros | Curtosis excedente | Asimetría |
|---:|---:|---:|---:|---:|
| 1 s | 113.183.999 | 45,3 % | 726,8 | 0,51 |
| 5 s | 22.636.799 | 26,3 % | 109,7 | −0,11 |
| 10 s | 11.318.399 | 18,4 % | 98,6 | −0,25 |
| 15 s | 7.545.599 | 14,0 % | 94,7 | −0,31 |

```mermaid
xychart-beta
    title "Fracción de retornos exactamente cero"
    x-axis ["1 s", "5 s", "10 s", "15 s"]
    y-axis "%" 0 --> 50
    bar [45.3, 26.3, 18.4, 14.0]
```

Casi la mitad de los segundos no mueve el precio y las colas son extremas. Agregar a 10–15 s reduce ceros y curtosis, y por eso los experimentos posteriores trabajan con barras de 10 s.

### 2. Firma de volatilidad (`volatility_signature.csv`, 1.309 días completos comunes)

| Horizonte | Variación realizada | Razón respecto de 15 s |
|---:|---:|---:|
| 1 s | 0,528 | 0,724 |
| 5 s | 0,657 | 0,902 |
| 10 s | 0,706 | 0,969 |
| 15 s | 0,729 | 1,000 |

La RV medida a 1 s es un 28 % menor que a 15 s: el ruido de microestructura (rebote y ceros) sesga los estimadores ingenuos a la frecuencia más alta. Esta es la motivación del estimador Fourier de [fourier](https://github.com/Miguithub/fourier).

### 3. GARCH(1,1) mensual (`garch_reference_summary.csv`, 172 ajustes de referencia, 236 aceptados en total)

| Horizonte | σ mediana (bps) | Persistencia ρ mediana | Meses con ρ ≈ 1 | ACF(1) mediana del residuo |
|---:|---:|---:|---:|---:|
| 1 s | 0,42 | 0,99966 | 16 % | 0,120 |
| 5 s | 1,08 | 0,99978 | 35 % | 0,113 |
| 10 s | 1,63 | ≈1 | 58 % | 0,097 |
| 15 s | 2,04 | ≈1 | 60 % | 0,079 |

- La volatilidad es casi integrada dentro de cada mes. La semivida mediana a 1 s es de unos 1.658 s, calculada sobre los 36 meses con ρ < 1.
- En los 8 meses diagnósticos, GARCH normal obtuvo menor QLIKE de validación que GARCH-t y GJR-t en todos los horizontes.
- Los residuos conservan autocorrelación en media y curtosis alta (127 a 1 s y 12 a 15 s). Que el optimizador converja no significa que el modelo esté bien especificado.

### 4. Quiebres y estabilidad (`stability_summary.csv`)

| Ventana a cada lado | Rechazos HAC de varianza a 10 s | Rechazos de media |
|---:|---:|---:|
| 7 días | 1,1 % | 0 |
| 30 días | 15,1 % | 0 |
| 90 días | 37,9 % | 0 |

La media es estable. La varianza cambia más cuanto más amplia es la ventana. La segmentación por programación dinámica propone **27 cortes de régimen**, de los cuales 16 se mantienen al duplicar o reducir a la mitad la penalización. Ningún tramo obtuvo equivalencia certificada por TOST.

### 5. Muestra reducida que conserva la variabilidad (`key_findings.json`)

Una selección de 165 de 188 semanas (88 % de las filas) conserva al menos el 95,5 % de Σr², el 95,4 % de las semivariaciones y el 99,3 % de Σr⁴ en cada año y horizonte.

### Figuras

| Figura | Contenido |
|---|---|
| [Panorama](figuras/01_panorama_completo.png) | Precio, RV diaria, σ GARCH horaria y ρ mensual por horizonte |
| [Quiebres](figuras/02_quiebres_chow_varianza.png) | 27 fronteras, p-valores Holm HAC, magnitud del cambio y Chow clásico vs HAC |
| [Persistencia](figuras/03_persistencia_resumen.png) | ρ mensual con media, mediana y moda por año y horizonte |
| [Localización por tramo](figuras/04_localizacion_por_tramos.png) | Media, mediana y moda del precio y los retornos, y masa en cero por régimen |

## Qué decisiones fijó este análisis

| Hallazgo | Decisión en los experimentos |
|---|---|
| 45 % de ceros y curtosis de 727 a 1 s | Barras de 10 s como frecuencia base; 1 s solo para Fourier y wavelets |
| Firma de volatilidad creciente | Estimadores robustos al ruido (Fourier, Mancino-Mariotti-Toscano) |
| ρ ≈ 1 y quiebres de varianza | Baselines fuertes (persistencia, EWMA, HAR) y evaluación walk-forward |
| 27 regímenes | Reporte por régimen y bootstrap por bloques diarios |

## Método

1. Preparación: lectura columnar, verificación de rejilla de 1 s y `available_at_utc` para uniones causales.
2. Estadísticos por horizonte, por mes y por tramo (media, mediana, moda, momentos, semivariaciones).
3. GARCH(1,1) normal en cada mes y horizonte; GARCH-t y GJR-t en 8 meses diagnósticos. 80 % cronológico para estimación y 20 % para validación a un paso. Selección por QLIKE.
4. Quiebres: Chow de media y de log(media horaria de r²), con HAC Newey-West de 24 h, corrección de Holm y TOST con margen [0,8; 1,25].
5. Segmentación exacta por programación dinámica del log-RV diario, con penalización λ = 3·escala²·log N y sensibilidad λ/2 y 2λ.
6. Selección de semanas que preserva momentos y particiones de 28 días sin pérdida de filas.

## Pipeline (`pipeline/`)

Código Python del estudio (Python 3.12, `requirements.txt` fijado). El orden de ejecución es:

```bash
python -m pip install -r requirements.txt
python pipeline/analyze.py prepare --source RUTA_AL_PARQUET
python pipeline/analyze.py stability
python pipeline/cuts.py
python pipeline/structural.py
python pipeline/fit_full.py --workers 6
python pipeline/export_series.py
python pipeline/segment_stats.py
python pipeline/summaries.py
python pipeline/model_diagnostics.py
python pipeline/visual_report.py
python pipeline/verify_outputs.py
```

Pruebas: `python pipeline/test_pipeline.py` y `python pipeline/test_new_pipeline.py`. Las salidas se escriben en `results/`, relativo a los scripts.

## Archivos

| Archivo | Contenido |
|---|---|
| `summary.csv` | Distribución de retornos por horizonte |
| `volatility_signature.csv` | Firma de volatilidad |
| `garch_reference_summary.csv` | GARCH mensual por horizonte |
| `stability_summary.csv` | Contrastes de estabilidad |
| `key_findings.json` | Recuentos y conservación de momentos |
| `requirements.txt` | Entorno fijado de la ejecución (Python 3.12.14) |

## Límites

- Es un estudio descriptivo y retrospectivo. Los parámetros mensuales y los cortes se estimaron mirando toda la historia, así que no son features causales para un backtest.
- No rechazar un quiebre no prueba estabilidad. Los cortes son exploratorios y no tienen p-valores confirmatorios.
- Los cuatro horizontes salen de los mismos precios, por lo que no son cuatro validaciones independientes.
