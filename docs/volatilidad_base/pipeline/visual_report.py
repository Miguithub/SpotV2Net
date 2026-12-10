"""Publication-sized PNG plates and self-contained local HTML report."""
import analyze as a
import json,html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT=a.ROOT/'results'
COLORS={1:'#126e82',5:'#ee8b23',10:'#9867b0',15:'#c74758'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'figure.facecolor':'#f7f9fc','axes.facecolor':'white','savefig.facecolor':'#f7f9fc','axes.titleweight':'bold'})

def dates(x):return pd.to_datetime(x,utc=True)
def style_time(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
def finish(fig,name,note):
    fig.text(.04,.012,note,fontsize=9,color='#465267',va='bottom',wrap=True)
    fig.savefig(OUT/name,dpi=185,bbox_inches='tight');plt.close(fig);print('PNG',name,flush=True)
def table(ax,frame,widths=None,fontsize=10,bbox=None):
    ax.axis('off');tab=ax.table(cellText=frame.values,colLabels=frame.columns,loc='center',cellLoc='left',colWidths=widths,bbox=bbox)
    tab.auto_set_font_size(False);tab.set_fontsize(fontsize);tab.scale(1,1.55)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor('#e1e6ef')
        if r==0:cell.set_facecolor('#16374e');cell.set_text_props(color='white',weight='bold')
        else:cell.set_facecolor('#ffffff' if r%2 else '#edf2f8')
    return tab
def fnum(x,n=5):return 'N/D' if pd.isna(x) else f'{x:.{n}f}'

def panorama():
    price=pd.read_csv(OUT/'close_hourly.csv');daily=pd.read_csv(OUT/'daily.csv');rho=pd.read_csv(OUT/'persistencia_mensual.csv');vol=pd.read_csv(OUT/'garch_volatility_hourly.csv');summary=pd.read_csv(OUT/'summary.csv')
    fig,ax=plt.subplots(5,1,figsize=(17,22),gridspec_kw={'height_ratios':[2,1.5,1.5,1.5,1.1]});fig.subplots_adjust(top=.93,bottom=.065,hspace=.42)
    fig.suptitle('BTCUSDT · La serie completa, sin recortes\nClose, variación realizada y persistencia de volatilidad',fontsize=23,x=.04,ha='left')
    t=pd.to_datetime(price.hour,unit='h',utc=True)
    ax[0].fill_between(t,price['min']/1000,price['max']/1000,color='#b4cad8',label='Rango horario de todos los segundos');ax[0].plot(t,price['last']/1000,color='#16374e',lw=.65,label='Último Close de cada hora');ax[0].set(ylabel='Close · miles de USDT',title='113.184.000 precios · abril 2023 a octubre 2026 · UTC');ax[0].legend(loc='upper left',ncol=2)
    for h in a.HORIZONS:
        d=daily[daily.horizon==h];r=rho[rho.horizon==h];v=vol[vol.horizon==h]
        ax[1].plot(pd.to_datetime(d.day,unit='D',utc=True),100*np.sqrt(d.rv),color=COLORS[h],lw=.75,alpha=.85,label=f'{h} s')
        ax[2].plot(pd.to_datetime(v.hour,unit='h',utc=True),v.sigma_median*10000,color=COLORS[h],lw=.5,alpha=.8,label=f'{h} s')
        ax[3].plot(dates(r.month_start),r.persistence,color=COLORS[h],marker='o',ms=3,lw=1,label=f'{h} s')
    ax[1].set(ylabel='100 × √Σ r² diario',title='Volatilidad realizada diaria · retornos no solapados');ax[1].legend(ncol=4)
    ax[2].set(ylabel='σ condicional · pb',title='GARCH(1,1) de referencia · mediana horaria de σ · sin anualizar',yscale='log');ax[2].legend(ncol=4)
    ax[3].axhline(1,color='#333',ls='--',lw=.8);ax[3].set(ylabel='ρ = α + β',title='43 estimaciones mensuales por horizonte · ρ cercano a 1 no certifica estabilidad');ax[3].legend(ncol=4)
    for axis in ax[:4]:style_time(axis)
    tab=pd.DataFrame({'Horizonte':[f'{h} s' for h in summary.horizon],'Retornos cero':[f'{x:.2%}' for x in summary.zero_fraction],'Desv. retorno (pb)':[f'{x*10000:.3f}' for x in summary['std']],'Curtosis excedente':[f'{x:.1f}' for x in summary.excess_kurtosis],'Σ r²':[f'{x:.6f}' for x in summary.rv]});table(ax[4],tab)
    finish(fig,'01_panorama_completo.png','Todos los segundos se conservan en los Parquet; la figura agrega para legibilidad. σ usa cada intervalo propio (1/5/10/15 s).\nAjustes mensuales retrospectivos: 80% estimación / 20% validación. Los gráficos no son señales causales de trading.')

def breaks():
    price=pd.read_csv(OUT/'close_hourly.csv');s=pd.read_csv(OUT/'stability.csv');b=pd.read_csv(OUT/'structural_consensus.csv');c=pd.read_csv(OUT/'quiebres_chow_robustos.csv');ss=pd.read_csv(OUT/'stability_summary.csv')
    fig,ax=plt.subplots(5,1,figsize=(17,23),gridspec_kw={'height_ratios':[1.4,1,1.2,1,2.5]});fig.subplots_adjust(top=.94,bottom=.06,hspace=.45)
    fig.suptitle('Quiebres: contraste estadístico y segmentación exploratoria',fontsize=23,x=.04,ha='left')
    ax[0].plot(pd.to_datetime(price.hour,unit='h',utc=True),price['last']/1000,color='#16374e',lw=.8)
    for i,t in enumerate(dates(b.cut_utc)):ax[0].axvline(t,color='#128d99',lw=.7,alpha=.65,label='Cortes de estructura de varianza' if i==0 else None)
    ax[0].set(ylabel='Close · miles USDT',title=f'{len(b)} fronteras exploratorias → {len(b)+1} tramos');ax[0].legend();style_time(ax[0])
    pivot=s[s.window_days==30].pivot(index='horizon',columns='cut_utc',values='vol_hac_p_holm').sort_index();values=-np.log10(np.maximum(pivot.values,1e-12))
    im=ax[1].imshow(values,aspect='auto',cmap='YlOrRd',vmin=0,vmax=6,interpolation='nearest');ax[1].set_yticks(range(4),[f'{h} s' for h in pivot.index]);ix=np.linspace(0,len(pivot.columns)-1,9,dtype=int);ax[1].set_xticks(ix,[str(pivot.columns[j])[:7] for j in ix]);ax[1].set_title('Varianza: −log10(p ajustado Holm) · HAC 24 h · 30 días a cada lado');fig.colorbar(im,ax=ax[1],label='1,301 corresponde a p = 0,05',fraction=.02,pad=.015)
    for h in a.HORIZONS:
        q=s[(s.window_days==30)&(s.horizon==h)];ax[2].plot(dates(q.cut_utc),q.variance_ratio,color=COLORS[h],lw=.9,label=f'{h} s')
    ax[2].axhspan(.8,1.25,color='#5da48b',alpha=.16,label='Banda de equivalencia');ax[2].axhline(1,color='gray',lw=.8);ax[2].set(ylabel='Varianza después / antes',yscale='log',title='Magnitud del cambio · medias geométricas del segundo momento horario');ax[2].legend(ncol=5);style_time(ax[2])
    x=np.arange(len(ss));ax[3].bar(x-.18,100*ss.variance_chow_rejections/ss.n_tests,.36,label='Chow clásico',color='#b7c6d5');ax[3].bar(x+.18,ss.variance_hac_reject_pct,.36,label='Wald robusto HAC',color='#126e82');ax[3].set_xticks(x,[f'{int(r.horizon)}s / {int(r.days_each_side)}d' for r in ss.itertuples()]);ax[3].set(ylabel='% contrastes rechazados',title='Chow clásico puede exagerar evidencia bajo dependencia temporal · Holm en ambos');ax[3].legend()
    bt=pd.DataFrame({'Fecha UTC':b.cut_utc.str[:10],'Horizontes':b.horizons.astype(str),'Ratio local 21d':[f'{v:.2f}×' for v in b.median_variance_ratio_21d],'Soporte λ/2':b['support_penalty_0.5'].astype(str),'Soporte 2λ':b['support_penalty_2.0'].astype(str)})
    table(ax[4],bt,fontsize=9,bbox=[0,0,1,1])
    finish(fig,'02_quiebres_chow_varianza.png',f'Chow: fechas semanales prefijadas, ventanas 7/30/90 días; HAC usa el calendario horario real. {len(c)} fechas de 30d con rechazo robusto en ≥3 horizontes.\nSegmentación: coste cuadrático de log-RV diario ajustado por día de semana; mínimo 21 días; consenso ≥3 horizontes. Fechas seleccionadas ex post, no confirmatorias.')

def persistence():
    s=pd.read_csv(OUT/'persistencia_media_mediana_moda.csv');ref=pd.read_csv(OUT/'persistencia_mensual.csv');reg=pd.read_csv(OUT/'persistencia_por_regimen.csv')
    main=s[s.group_type.isin(['total','year'])].copy();main=main.sort_values(['group_type','tramo','horizon'])
    fig,ax=plt.subplots(2,1,figsize=(17,17),gridspec_kw={'height_ratios':[1,2.2]});fig.subplots_adjust(top=.91,bottom=.07,hspace=.24);fig.suptitle('Persistencia de volatilidad · media, mediana y moda por intervalo\nUnidad estadística: un ajuste mensual, no cada segundo',fontsize=22,x=.04,ha='left')
    for h in a.HORIZONS:
        g=ref[ref.horizon==h];ax[0].plot(dates(g.month_start),g.persistence,color=COLORS[h],marker='o',ms=4,label=f'{h} s')
    ax[0].axhline(1,color='gray',ls='--');ax[0].set(ylabel='ρ = α + β',title='GARCH normal como referencia común en todos los meses');ax[0].legend(ncol=4);style_time(ax[0])
    frame=pd.DataFrame({'Tramo':main.tramo,'h':[f'{h}s' for h in main.horizon],'N meses':main.n_monthly_estimates,'Media':main.rho_mean.map(fnum),'Mediana':main.rho_median.map(fnum),'Moda (intervalo .001)':main.mode_interval,'Frecuencia modal':[f'{x:.0%}' if pd.notna(x) else 'N/D' for x in main.mode_share]});table(ax[1],frame,fontsize=10)
    finish(fig,'03_persistencia_resumen.png','Moda: intervalo fijo de ancho 0,001; se muestran todos los empates y N/D si N < 3. El extremo 1 está incluido en [0,999, 1,000].\nρ alto mide persistencia condicional; no demuestra constancia de parámetros ni existencia de varianza incondicional cuando ρ ≈ 1.')
    for h in a.HORIZONS:
        g=reg[reg.horizon==h].copy();r=ref[ref.horizon==h]
        fig,ax=plt.subplots(2,1,figsize=(18,20),gridspec_kw={'height_ratios':[1,3.4]});fig.subplots_adjust(top=.93,bottom=.065,hspace=.24);fig.suptitle(f'Persistencia por tramos de varianza · retornos {h} segundos',fontsize=24,x=.04,ha='left')
        ax[0].plot(dates(r.month_start),r.persistence,marker='o',color=COLORS[h]);ax[0].axhline(1,color='gray',ls='--')
        for j,row in enumerate(g.itertuples()):
            if j%2==0:ax[0].axvspan(pd.Timestamp(row.start_utc),pd.Timestamp(row.end_exclusive_utc),color='#126e82',alpha=.08)
        ax[0].set(ylabel='ρ mensual',title='Mes asignado al tramo que contiene su punto medio · no es un ajuste independiente por régimen');style_time(ax[0])
        frame=pd.DataFrame({'Tramo':g.regime,'Inicio UTC':g.start_utc.str[:10],'Fin exclusivo':g.end_exclusive_utc.str[:10],'N meses':g.n_monthly_estimates,'Media':g.rho_mean.map(fnum),'Mediana':g.rho_median.map(fnum),'Moda (intervalo .001)':g.mode_interval})
        table(ax[1],frame,widths=[.055,.12,.12,.065,.09,.09,.46],fontsize=9,bbox=[0,0,1,1])
        finish(fig,f'persistencia_por_tramos_{h}s.png','Media/mediana no ponderadas de estimaciones mensuales. Un tramo corto puede tener 0–2 ajustes: no permite inferir una moda estable.\nLos parámetros mensuales pueden usar datos fuera del tramo que contiene su punto medio; los tramos y las asignaciones son descriptivos y retrospectivos.')

def locations():
    stats=pd.read_csv(OUT/'estadisticos_por_tramo.csv');g=stats[stats.variable=='Close'];x=np.arange(len(g))
    fig,ax=plt.subplots(4,1,figsize=(17,21),gridspec_kw={'height_ratios':[1,1,1,2]});fig.subplots_adjust(top=.94,bottom=.065,hspace=.44);fig.suptitle('Media, mediana y moda del Close y de los retornos · por tramo',fontsize=23,x=.04,ha='left')
    for label,col,style in [('Media','mean','o-'),('Mediana','median','s-'),('Moda empírica','mode','^-')]:ax[0].plot(x,g[col]/1000,style,ms=4,label=label)
    ax[0].set(ylabel='Close · miles USDT',title='Precio: se utiliza cada observación del tramo');ax[0].legend(ncol=3)
    for h in a.HORIZONS:
        d=stats[(stats.variable=='log_return')&(stats.horizon==h)]
        ax[1].plot(x,d['mean']*10000,'o-',ms=3,color=COLORS[h],label=f'{h} s');ax[2].plot(x,d.zero_fraction*100,'o-',ms=3,color=COLORS[h],label=f'{h} s')
    ax[1].axhline(0,color='gray',lw=.8);ax[1].set(ylabel='Media retorno · pb',title='Retorno logarítmico medio por observación · diferente escala temporal en cada curva');ax[1].legend(ncol=4)
    ax[2].set(ylabel='% retornos cero',title='Discreción del precio: masa en cero por horizonte');ax[2].legend(ncol=4)
    for axis in ax[:3]:axis.set_xticks(x,g.regime,rotation=45)
    ranges=[]
    for h in a.HORIZONS:
        d=stats[(stats.variable=='log_return')&(stats.horizon==h)]
        ranges.append({'Horizonte':f'{h}s','Medianas por tramo (pb)':f'{d["median"].min()*10000:.6g} a {d["median"].max()*10000:.6g}','Modas por tramo (pb)':f'{d["mode"].min()*10000:.6g} a {d["mode"].max()*10000:.6g}','Tramos con moda única':f'{int((d.mode_ties==1).sum())}/{len(d)}'})
    table(ax[3],pd.DataFrame(ranges),fontsize=11)
    finish(fig,'04_localizacion_por_tramos.png','Moda empírica exacta de los valores numéricos analizados; los empates están registrados en el CSV. Precio original conservado como Decimal128 en Parquet.\nClose y retornos son variables diferentes de ρ. No se interpreta una tendencia del precio como persistencia GARCH.')
    for h in a.HORIZONS:
        d=stats[(stats.variable=='log_return')&(stats.horizon==h)]
        fig,ax=plt.subplots(figsize=(17,15));fig.subplots_adjust(top=.91,bottom=.07);fig.suptitle(f'Estadísticos exactos por tramo · retornos {h}s',fontsize=23,x=.04,ha='left')
        frame=pd.DataFrame({'Tramo':d.regime,'Inicio UTC':d.start_utc.str[:10],'N retornos':[f'{n:,}' for n in d.n],'Media (pb)':[f'{v*10000:.6f}' for v in d['mean']],'Mediana (pb)':[f'{v*10000:.6f}' for v in d['median']],'Moda (pb)':[f'{v*10000:.6f}' for v in d['mode']],'Desv. (pb)':[f'{v*10000:.4f}' for v in d['std']],'Ceros':[f'{v:.2%}' for v in d.zero_fraction]});table(ax,frame,fontsize=10)
        finish(fig,f'estadisticos_retornos_tramos_{h}s.png','Los cortes se asignan por timestamp del extremo final del retorno. CSV complementario: estadisticos_por_tramo.csv.\nRetornos no solapados sobre rejilla UTC; sin rellenado, sin winsorización y sin eliminación de extremos.')
    fig,ax=plt.subplots(figsize=(17,15));fig.subplots_adjust(top=.91,bottom=.07);fig.suptitle('Estadísticos del Close por tramo · todos los segundos',fontsize=23,x=.04,ha='left')
    frame=pd.DataFrame({'Tramo':g.regime,'Inicio UTC':g.start_utc.str[:10],'Media USDT':[f'{v:,.2f}' for v in g['mean']],'Mediana USDT':[f'{v:,.2f}' for v in g['median']],'Moda USDT':[f'{v:,.2f}' for v in g['mode']],'Desv. USDT':[f'{v:,.2f}' for v in g['std']],'Frecuencia modal':[f'{v:.3%}' for v in g.mode_frequency]});table(ax,frame,fontsize=10)
    finish(fig,'estadisticos_close_tramos.png','Moda del precio observado, no de su distribución continua latente. Estadísticos calculados en float64; fuente y exportación preservan Close Decimal128 exacto.')

def report():
    audit=json.loads((OUT/'audit.json').read_text());s=pd.read_csv(OUT/'summary.csv');g=pd.read_csv(OUT/'garch_reference_summary.csv');st=pd.read_csv(OUT/'stability_summary.csv');sig=pd.read_csv(OUT/'volatility_signature.csv');coverage=pd.read_csv(OUT/'subset_coverage.csv');b=pd.read_csv(OUT/'structural_consensus.csv');manifest=pd.read_csv(OUT/'serie_completa_manifest.csv');models=pd.read_csv(OUT/'garch_models.csv')
    findings={'rows':audit['rows'],'source_bytes':audit['bytes'],'regimes':len(b)+1,'structural_breaks':len(b),'source_gaps':audit['gaps'],'reference_models':len(pd.read_csv(OUT/'persistencia_mensual.csv')),'model_attempts':len(models),'model_accepted':int(models.accepted.sum()),'derived_files':len(manifest),'derived_rows':int(manifest.rows.sum()),'derived_bytes':int(manifest.bytes.sum()),'retained_fraction_subset':float(coverage.retained_n_fraction.min()),'minimum_rv_preserved':float(coverage.retained_rv.min()),'minimum_semivariance_preserved':float(coverage[['retained_rv_up','retained_rv_down']].min().min()),'minimum_fourth_raw_moment_preserved':float(coverage.retained_sum_r4.min())}
    a.dump(OUT/'key_findings.json',findings)
    sections=[('<h1>BTCUSDT: Close original · abril 2023 – octubre 2026</h1>'),'<p>Informe reproducible · 1 de diciembre de 2026 · timestamps UTC. Análisis descriptivo retrospectivo.</p>',f'<p><b>{audit["rows"]:,} precios, {len(manifest)} archivos mensuales derivados, {len(b)} cortes exploratorios.</b> No se detectaron huecos, precios inválidos o timestamps duplicados. Ausencia de flags de imputación no constituye auditoría externa de procedencia.</p>', '<h2>Lectura de la serie</h2>','<p>La masa de retornos cero, las colas muy pesadas y los cambios de varianza impiden tratar los segundos como réplicas independientes de una distribución constante. El agregado a mayor horizonte cambia la variación realizada: conservar una fracción del segundo momento no garantiza conservar toda la distribución, sus dependencias o la predictibilidad.</p>',s.to_html(index=False,float_format=lambda v:f'{v:.6g}'),'<h2>GARCH y persistencia</h2>',g.to_html(index=False,float_format=lambda v:f'{v:.6g}'),'<p>GARCH(1,1) normal en cada mes/horizonte como referencia homogénea; GARCH-t y GJR-t en ocho meses diagnósticos (máximo y mediana de RV anual). 80% cronológico para estimación y 20% para validación de un paso con actualización usando retornos ya observados. Escalado por desviación del entrenamiento; log-verosimilitud normalizada por N; covarianza robusta. QLIKE selecciona variantes únicamente en esos ocho meses: el mismo bloque no es una prueba final independiente.</p>','<p>ρ=α+β para GARCH y ρ=α+β+γ/2 para GJR con innovaciones simétricas. La media y mediana de ρ tienen un ajuste mensual como unidad. Moda por intervalo fijo 0,001, todos los empates explícitos; N/D con menos de tres estimaciones. La semivida se expresa en segundos y se omite cerca de la frontera unitaria. No se presenta varianza incondicional finita si ρ≈1. La covarianza robusta y los contrastes asintóticos son frágiles con colas extremas y parámetros en la frontera.</p>','<p>Para describir ρ por régimen, se asigna cada ajuste mensual al régimen que contiene el punto medio del mes. No son reestimaciones independientes sobre cada régimen; un mes puede cruzar un corte. Los estadísticos de Close y retornos por régimen sí usan exactamente todas las observaciones de ese régimen.</p>','<h2>Quiebres y estabilidad</h2>',st.to_html(index=False),'<p>Chow clásico de media: igualdad de intercepto en retornos. Varianza: cambio del intercepto de log(media horaria de r²), proxy del segundo momento, no un test directo de parámetros GARCH. Fechas semanales prefijadas y ventanas de 7/30/90 días a cada lado. Wald con HAC Newey–West de 24 horas, conservando distancias reales del calendario. Holm a través de horizontes, ventanas y cortes por familia de contraste. No rechazar un cambio no prueba estabilidad: TOST busca equivalencia de razón de varianzas dentro de [0,8;1,25]. Los intervalos de confianza de razones son puntuales.</p>','<p>Segmentación exploratoria: programación dinámica exacta minimizando SSE penalizado de log-RV diario ajustado por día de semana. Mínimo 21 días; λ=3·escala_robusta²·log(N). Consenso de al menos tres horizontes en ±7 días; sensibilidad λ/2 y 2λ. Estas fechas se eligieron mirando toda la historia: no tienen p-valores confirmatorios ni precisión garantizada de un día. Algunos cortes no sobreviven la penalización mayor.</p>',b.to_html(index=False,float_format=lambda v:f'{v:.4g}'),'<h2>Agregación temporal</h2>',sig.to_html(index=False,float_format=lambda v:f'{v:.6g}'),'<p>La firma de volatilidad usa únicamente días completos comunes a los cuatro horizontes. σ se expresa por intervalo propio; comparar σ de 1 y 15 segundos sin normalizar tiempo no compara riesgo equivalente.</p>','<h2>Cortes y conservación del 95%</h2>',coverage.to_html(index=False,float_format=lambda v:f'{v:.6g}'),'<p>Dos entregas distintas: (1) la serie completa y particion_completa_28d.csv conservan el 100% de las filas y la información disponible; los fragmentos incluyen contexto previo de hasta 15 segundos. (2) recommended_subsets.csv propone una selección retrospectiva de semanas, con al menos 95% de Σr², semivariaciones positiva/negativa y Σr⁴ en cada año y horizonte. No es una garantía universal de “95% de toda variabilidad”, ni una selección globalmente mínima. Su varianza por observación aumenta al excluir semanas tranquilas: no usar como muestra aleatoria o test de producción. No concatenar tramos separados calculando retornos sobre los huecos.</p>','<h2>Archivos y uso causal</h2>','<p>El Parquet fuente completo está copiado en la carpeta Drive. serie_completa contiene 43 Parquet con todos los Close originales, timestamps de apertura/cierre/disponibilidad, retornos, σ GARCH de referencia, ρ y σ del modelo seleccionado. Close se conserva como Decimal128; σ como float32; retornos y ρ como float64. Null significa fuera de rejilla o retorno inicial no disponible, no cero. phase: 0=no disponible, 1=entrenamiento, 2=validación, 3=otro fragmento retrospectivo. Los parámetros mensuales estimados con datos del mismo mes y las fronteras exploratorias NO deben usarse como features causales de ese mes. Para entrenamiento predictivo se requiere walk-forward con parámetros ajustados exclusivamente antes del timestamp de disponibilidad.</p>','<p>Los arranques de optimización del estudio previo solo se habilitan cuando timestamps y patrón de ceros coinciden y la diferencia máxima de retorno es ≤1e-12. Todos los modelos se vuelven a estimar con estos datos; no se copian estimaciones como resultados. La comparación entre el estudio anterior de más años y este archivo no identifica por sí sola efectos de limpieza.</p>','<h2>Fuentes metodológicas</h2>','<p><a href="https://arch.readthedocs.io/en/stable/univariate/univariate_volatility_modeling.html">Documentación oficial arch: GARCH, GJR y Student-t</a>; <a href="https://arch.readthedocs.io/en/stable/univariate/generated/generated/arch.univariate.base.ARCHModel.fit.html">Estimación y covarianza robusta</a>; <a href="https://www.nber.org/papers/t0264">Diebold e Inoue: memoria larga y cambios de régimen</a>. La posibilidad de confundir persistencia y cambios de régimen motiva separar ambos diagnósticos.</p>','<h2>Láminas PNG</h2>']
    sections.insert(sections.index('<h2>Agregación temporal</h2>'),'<p>Los cuatro horizontes proceden de los mismos precios. El consenso entre escalas evalúa sensibilidad a la agregación, pero no representa cuatro validaciones estadísticamente independientes. Los 27 cortes propuestos tampoco prueban homogeneidad dentro de cada tramo: 16 mantienen soporte de al menos tres horizontes tanto con λ/2 como con 2λ.</p>')
    diagnostic=pd.read_csv(OUT/'diagnostico_residuos.csv')
    at=sections.index('<h2>Quiebres y estabilidad</h2>')
    sections[at:at]=['<h2>Qué queda sin explicar</h2>',diagnostic.to_html(index=False,float_format=lambda v:f'{v:.6g}'),'<p>La autocorrelación mediana del residuo estandarizado es 0,120 a 1s y 0,079 a 15s. La curtosis excedente mediana residual es 127,5 y 12,1, respectivamente. Por ello, convergencia del optimizador no significa adecuación completa del modelo: persisten dependencia en media y colas pesadas. La covarianza robusta Bollerslev–Wooldridge no soluciona una media mal especificada ni es la HAC temporal usada en los contrastes de quiebre.</p>','<p>En los ocho meses diagnósticos, GARCH normal obtiene menor QLIKE de validación que las variantes t/GJR-t en todos los horizontes. Esto compara la predicción de segundo momento en esos bloques, no demuestra normalidad de innovaciones ni superioridad universal. La próxima comparación predictiva razonable sería AR-GARCH frente a alternativas de volatilidad realizada, con selección y prueba temporal separadas y ajustes solo con datos pasados. No se ejecutó esa comparación en este estudio descriptivo.</p>','<p>La semivida resumida excluye meses cerca de la frontera unitaria: no representa todos los meses. Tampoco se interpreta el intervalo modal [0,999;1,000] como precisión de la estimación de persistencia.</p>']
    for p in sorted(OUT.glob('*.png')):sections.append(f'<h3>{html.escape(p.name)}</h3><a href="{p.name}"><img src="{p.name}" style="max-width:100%"></a>')
    sections.append('<h2>Tablas descargables</h2><ul>'+''.join(f'<li><a href="{p.name}">{p.name}</a></li>' for p in sorted(OUT.glob('*.csv')) )+'</ul>')
    document='<!doctype html><html lang="es"><meta charset="utf-8"><title>BTCUSDT · análisis original</title><style>body{font:16px/1.6 system-ui;max-width:1300px;margin:40px auto;padding:20px;color:#16374e}table{display:block;overflow:auto;border-collapse:collapse;font-size:12px}td,th{padding:7px;border:1px solid #ddd}h1,h2{line-height:1.2}img{border:1px solid #ddd}</style>'+''.join(sections)+'</html>'
    (OUT/'INFORME.html').write_text(document,encoding='utf-8')

if __name__=='__main__':
    panorama();breaks();persistence();locations();report()
