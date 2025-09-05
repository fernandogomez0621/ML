import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def show_univariate_analysis(df):
    """Análisis univariado profesional con distribución optimizada"""
    
    st.header("📈 Análisis Univariado Avanzado")
    st.markdown("""
    <div style='background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); 
                padding: 1rem; border-radius: 10px; margin-bottom: 2rem;'>
        <h4 style='color: white; margin: 0;'>🎯 Análisis Estadístico Completo</h4>
        <p style='color: white; margin: 0; opacity: 0.9;'>
        Exploración detallada de variables numéricas con estadísticas avanzadas y visualizaciones profesionales
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Variables numéricas organizadas por categoría
    variable_categories = {
        "💰 Variables Financieras": ['price'],
        "🏠 Características Estructurales": ['bedrooms', 'bathrooms', 'floors', 'grade'],
        "📏 Variables de Área": ['sqft_living', 'sqft_lot', 'sqft_above', 'sqft_basement', 'sqft_living15', 'sqft_lot15'],
        "📅 Variables Temporales": ['yr_built', 'yr_renovated'],
        "🗺️ Variables Geográficas": ['lat', 'long']
    }
    
    # Panel de control lateral
    with st.sidebar:
        st.subheader("🎛️ Panel de Control")
        
        # Selector de categoría
        selected_category = st.selectbox(
            "📂 Categoría:",
            list(variable_categories.keys())
        )
        
        # Selector de variable específica
        available_vars = variable_categories[selected_category]
        selected_var = st.selectbox(
            "📊 Variable:",
            available_vars
        )
        
        # Opciones de análisis
        st.subheader("⚙️ Opciones de Análisis")
        show_outliers = st.checkbox("🎯 Mostrar análisis de outliers", True)
        show_normality = st.checkbox("📈 Pruebas de normalidad", True)
        show_percentiles = st.checkbox("📊 Análisis de percentiles", True)
        
        # Configuración de bins para histogramas
        n_bins = st.slider("🗃️ Número de bins (histograma):", 10, 100, 30)
    
    # Preparar datos
    data = df[selected_var].dropna()
    n_total = len(df)
    n_valid = len(data)
    missing_pct = ((n_total - n_valid) / n_total) * 100
    
    # SECCIÓN 1: RESUMEN EJECUTIVO
    st.subheader("📋 Resumen Ejecutivo")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            label="📊 Observaciones",
            value=f"{n_valid:,}",
            delta=f"-{missing_pct:.1f}% missing" if missing_pct > 0 else "Completo"
        )
    
    with col2:
        mean_val = data.mean()
        median_val = data.median()
        skew_interpretation = "Sesgado izq." if data.skew() < -0.5 else "Sesgado der." if data.skew() > 0.5 else "Simétrico"
        st.metric(
            label="📈 Tendencia Central",
            value=f"{mean_val:,.0f}" if 'price' in selected_var else f"{mean_val:.2f}",
            delta=skew_interpretation
        )
    
    with col3:
        std_val = data.std()
        cv = (std_val / mean_val) * 100 if mean_val != 0 else 0
        variability = "Alta" if cv > 50 else "Moderada" if cv > 20 else "Baja"
        st.metric(
            label="📊 Variabilidad",
            value=f"{cv:.1f}% CV",
            delta=variability
        )
    
    with col4:
        q1, q3 = data.quantile([0.25, 0.75])
        iqr = q3 - q1
        outlier_count = len(data[(data < q1 - 1.5*iqr) | (data > q3 + 1.5*iqr)])
        outlier_pct = (outlier_count / len(data)) * 100
        st.metric(
            label="🎯 Outliers",
            value=f"{outlier_count}",
            delta=f"{outlier_pct:.1f}%" if outlier_pct > 0 else "Sin outliers"
        )
    
    with col5:
        range_val = data.max() - data.min()
        st.metric(
            label="📏 Rango",
            value=f"{range_val:,.0f}" if 'price' in selected_var or 'sqft' in selected_var else f"{range_val:.2f}",
            delta=f"Min: {data.min():.0f}"
        )
    
    st.markdown("---")
    
    # SECCIÓN 2: VISUALIZACIONES PRINCIPALES
    st.subheader("📊 Análisis Visual Avanzado")
    
    # Crear subplots principales
    fig_main = make_subplots(
        rows=2, cols=3,
        subplot_titles=('Histograma con Curva Normal', 'Box Plot Detallado', 'Violin Plot',
                       'Q-Q Plot', 'Distribución Acumulativa', 'Análisis de Densidad'),
        specs=[[{"secondary_y": True}, {}, {}],
               [{}, {}, {}]]
    )
    
    # 1. Histograma con curva normal
    fig_main.add_trace(
        go.Histogram(x=data, nbinsx=n_bins, name='Distribución Real',
                    marker_color='rgba(55, 128, 191, 0.7)',
                    histnorm='probability density'),
        row=1, col=1
    )
    
    # Curva normal superpuesta
    x_normal = np.linspace(data.min(), data.max(), 100)
    y_normal = stats.norm.pdf(x_normal, data.mean(), data.std())
    fig_main.add_trace(
        go.Scatter(x=x_normal, y=y_normal, mode='lines', name='Curva Normal',
                  line=dict(color='red', width=2, dash='dash')),
        row=1, col=1, secondary_y=True
    )
    
    # 2. Box Plot mejorado
    fig_main.add_trace(
        go.Box(y=data, name=selected_var, 
               boxpoints='outliers',
               marker_color='rgba(128, 177, 211, 0.8)',
               boxmean=True),
        row=1, col=2
    )
    
    # 3. Violin Plot
    fig_main.add_trace(
        go.Violin(y=data, name=selected_var,
                 box_visible=True, meanline_visible=True,
                 fillcolor='rgba(219, 64, 82, 0.7)',
                 line_color='rgba(219, 64, 82, 1.0)'),
        row=1, col=3
    )
    
    # 4. Q-Q Plot
    qq_data = stats.probplot(data, dist="norm")
    fig_main.add_trace(
        go.Scatter(x=qq_data[0][0], y=qq_data[0][1], mode='markers',
                  name='Q-Q Plot', marker=dict(color='green', size=4)),
        row=2, col=1
    )
    # Línea de referencia Q-Q
    fig_main.add_trace(
        go.Scatter(x=qq_data[0][0], y=qq_data[1][1] + qq_data[1][0]*qq_data[0][0],
                  mode='lines', name='Línea Teórica',
                  line=dict(color='red', dash='dash')),
        row=2, col=1
    )
    
    # 5. Distribución Acumulativa (CDF)
    sorted_data = np.sort(data)
    cumulative = np.arange(1, len(sorted_data)+1) / len(sorted_data)
    fig_main.add_trace(
        go.Scatter(x=sorted_data, y=cumulative, mode='lines',
                  name='CDF Empírica', line=dict(color='purple', width=3)),
        row=2, col=2
    )
    
    # 6. Análisis de Densidad (KDE)
    try:
        kde_data = stats.gaussian_kde(data)
        x_kde = np.linspace(data.min(), data.max(), 200)
        y_kde = kde_data(x_kde)
        fig_main.add_trace(
            go.Scatter(x=x_kde, y=y_kde, mode='lines', fill='tozeroy',
                      name='Densidad KDE', 
                      fillcolor='rgba(255, 193, 7, 0.3)',
                      line=dict(color='orange', width=2)),
            row=2, col=3
        )
    except:
        fig_main.add_annotation(
            text="KDE no disponible", x=0.5, y=0.5,
            xref="x6", yref="y6", showarrow=False
        )
    
    fig_main.update_layout(height=700, showlegend=False, title_text=f"Panel de Análisis: {selected_var}")
    st.plotly_chart(fig_main, use_container_width=True)
    
    st.markdown("---")
    
    # SECCIÓN 3: ESTADÍSTICAS DETALLADAS
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.subheader("📈 Estadísticas Descriptivas")
        
        # Crear tabla de estadísticas más elegante
        stats_data = {
            'Medidas de Tendencia Central': {
                'Media Aritmética': f"{data.mean():.2f}",
                'Media Geométrica': f"{stats.gmean(data[data > 0]):.2f}" if (data > 0).all() else "N/A",
                'Media Armónica': f"{stats.hmean(data[data > 0]):.2f}" if (data > 0).all() else "N/A",
                'Mediana': f"{data.median():.2f}",
                'Moda': f"{data.mode().iloc[0]:.2f}" if not data.mode().empty else "No única"
            },
            'Medidas de Dispersión': {
                'Desviación Estándar': f"{data.std():.2f}",
                'Varianza': f"{data.var():.2f}",
                'Coeficiente de Variación': f"{(data.std()/data.mean()*100):.2f}%",
                'Rango Total': f"{data.max() - data.min():.2f}",
                'Rango Intercuartílico (IQR)': f"{data.quantile(0.75) - data.quantile(0.25):.2f}",
                'Intervalo IQR': f"[{data.quantile(0.25):.2f} - {data.quantile(0.75):.2f}]",
                'Límite Inferior IQR': f"{data.quantile(0.25) - 1.5*(data.quantile(0.75) - data.quantile(0.25)):.2f}",
                'Límite Superior IQR': f"{data.quantile(0.25) + 1.5*(data.quantile(0.75) - data.quantile(0.25)):.2f}"
            },
            'Medidas de Forma': {
                'Asimetría (Skewness)': f"{data.skew():.3f}",
                'Curtosis': f"{data.kurtosis():.3f}",
                'Interpretación Asimetría': interpret_skewness(data.skew()),
                'Interpretación Curtosis': interpret_kurtosis(data.kurtosis())
            }
        }
        
        for category, measures in stats_data.items():
            with st.expander(f"📊 {category}", expanded=True):
                for measure, value in measures.items():
                    col_a, col_b = st.columns([2, 1])
                    with col_a:
                        st.write(f"**{measure}:**")
                    with col_b:
                        st.write(value)
    
    with col_right:
        if show_percentiles:
            st.subheader("📊 Análisis de Percentiles")
            
            # Tabla de percentiles
            percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
            perc_values = [data.quantile(p/100) for p in percentiles]
            
            perc_df = pd.DataFrame({
                'Percentil': [f"{p}%" for p in percentiles],
                'Valor': [f"{v:.2f}" for v in perc_values]
            })
            
            st.dataframe(perc_df, use_container_width=True, hide_index=True)
            
            # Gráfico de percentiles
            fig_perc = go.Figure()
            fig_perc.add_trace(go.Scatter(
                x=percentiles, y=perc_values, mode='lines+markers',
                name='Percentiles', line=dict(color='blue', width=3),
                marker=dict(size=8, color='red')
            ))
            fig_perc.update_layout(
                title="Curva de Percentiles",
                xaxis_title="Percentil (%)",
                yaxis_title="Valor",
                height=300
            )
            st.plotly_chart(fig_perc, use_container_width=True)
    
    # SECCIÓN 4: ANÁLISIS DE OUTLIERS (si está habilitado)
    if show_outliers:
        st.markdown("---")
        st.subheader("🎯 Análisis Detallado de Outliers")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Método IQR
            q1 = data.quantile(0.25)
            q3 = data.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            outliers_iqr = data[(data < lower_bound) | (data > upper_bound)]
            
            st.write("**📊 Método IQR (Rango Intercuartílico)**")
            outlier_metrics_iqr = {
                'Total Outliers': len(outliers_iqr),
                'Porcentaje': f"{(len(outliers_iqr)/len(data)*100):.2f}%",
                'Límite Inferior': f"{lower_bound:.2f}",
                'Límite Superior': f"{upper_bound:.2f}",
                'Outlier Mínimo': f"{outliers_iqr.min():.2f}" if len(outliers_iqr) > 0 else "N/A",
                'Outlier Máximo': f"{outliers_iqr.max():.2f}" if len(outliers_iqr) > 0 else "N/A"
            }
            
            for metric, value in outlier_metrics_iqr.items():
                st.metric(metric, value)
        
        with col2:
            # Método Z-Score
            z_scores = np.abs(stats.zscore(data))
            outliers_z = data[z_scores > 3]
            
            st.write("**📈 Método Z-Score (|z| > 3)**")
            outlier_metrics_z = {
                'Total Outliers': len(outliers_z),
                'Porcentaje': f"{(len(outliers_z)/len(data)*100):.2f}%",
                'Z-Score Máximo': f"{z_scores.max():.2f}",
                'Outlier Mínimo': f"{outliers_z.min():.2f}" if len(outliers_z) > 0 else "N/A",
                'Outlier Máximo': f"{outliers_z.max():.2f}" if len(outliers_z) > 0 else "N/A"
            }
            
            for metric, value in outlier_metrics_z.items():
                st.metric(metric, value)
    
    # SECCIÓN 5: PRUEBAS DE NORMALIDAD (si está habilitado)
    if show_normality:
        st.markdown("---")
        st.subheader("📈 Pruebas de Normalidad")
        
        col1, col2, col3 = st.columns(3)
        
        # Shapiro-Wilk (para muestras pequeñas)
        if len(data) <= 5000:
            with col1:
                shapiro_stat, shapiro_p = stats.shapiro(data[:5000])  # Limitamos para performance
                st.metric(
                    "🧪 Shapiro-Wilk",
                    f"p = {shapiro_p:.4f}",
                    f"{'Normal' if shapiro_p > 0.05 else 'No Normal'}"
                )
        
        # Kolmogorov-Smirnov
        with col2:
            ks_stat, ks_p = stats.kstest(data, 'norm', args=(data.mean(), data.std()))
            st.metric(
                "📊 Kolmogorov-Smirnov",
                f"p = {ks_p:.4f}",
                f"{'Normal' if ks_p > 0.05 else 'No Normal'}"
            )
        
        # Anderson-Darling
        with col3:
            ad_stat, ad_critical, ad_significance = stats.anderson(data)
            ad_normal = ad_stat < ad_critical[2]  # 5% significance level
            st.metric(
                "🔬 Anderson-Darling",
                f"stat = {ad_stat:.4f}",
                f"{'Normal' if ad_normal else 'No Normal'}"
            )
    
    # SECCIÓN 6: RECOMENDACIONES
    st.markdown("---")
    st.subheader("💡 Recomendaciones de Análisis")
    
    recommendations = generate_recommendations(data, selected_var)
    for i, rec in enumerate(recommendations, 1):
        st.info(f"**{i}.** {rec}")

def interpret_skewness(skewness):
    """Interpreta el valor de asimetría"""
    if skewness < -1:
        return "Muy sesgado a la izquierda"
    elif skewness < -0.5:
        return "Moderadamente sesgado a la izquierda"
    elif skewness < 0.5:
        return "Aproximadamente simétrico"
    elif skewness < 1:
        return "Moderadamente sesgado a la derecha"
    else:
        return "Muy sesgado a la derecha"

def interpret_kurtosis(kurtosis):
    """Interpreta el valor de curtosis"""
    if kurtosis < -1:
        return "Platicúrtica (colas ligeras)"
    elif kurtosis < 1:
        return "Mesocúrtica (normal)"
    else:
        return "Leptocúrtica (colas pesadas)"

def generate_recommendations(data, variable):
    """Genera recomendaciones basadas en el análisis"""
    recommendations = []
    
    # Análisis de asimetría
    skewness = data.skew()
    if abs(skewness) > 1:
        if 'price' in variable.lower():
            recommendations.append("La variable presenta alta asimetría. Considera transformaciones logarítmicas para modelado.")
        else:
            recommendations.append("Alta asimetría detectada. Evalúa transformaciones Box-Cox o raíz cuadrada.")
    
    # Análisis de outliers
    q1, q3 = data.quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = data[(data < q1 - 1.5*iqr) | (data > q3 + 1.5*iqr)]
    if len(outliers) > len(data) * 0.05:
        recommendations.append("Alto porcentaje de outliers (>5%). Investiga valores extremos antes de modelar.")
    
    # Análisis de variabilidad
    cv = (data.std() / data.mean()) * 100
    if cv > 50:
        recommendations.append("Alta variabilidad detectada. Considera segmentación o análisis por subgrupos.")
    
    # Análisis de normalidad
    _, ks_p = stats.kstest(data, 'norm', args=(data.mean(), data.std()))
    if ks_p < 0.05:
        recommendations.append("Distribución no normal. Utiliza métodos no paramétricos o transformaciones.")
    
    if not recommendations:
        recommendations.append("La variable presenta características favorables para análisis estándar.")
    
    return recommendations