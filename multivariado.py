import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from scipy import stats
import seaborn as sns

def show_multivariate_analysis(df):
    """Análisis multivariado profesional y completo"""
    
    # Header profesional
    st.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 1.5rem; border-radius: 15px; margin-bottom: 2rem; color: white;'>
        <h1 style='margin: 0; font-size: 2.2rem; font-weight: bold;'>📊 Análisis Multivariado</h1>
        <p style='margin: 0.5rem 0 0 0; font-size: 1.1rem; opacity: 0.9;'>
            Exploración de correlaciones, regresiones y relaciones complejas entre variables
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Variables numéricas para análisis
    numeric_cols = ['price', 'bedrooms', 'bathrooms', 'sqft_living', 
                    'sqft_lot', 'floors', 'waterfront', 'view', 'condition', 
                    'grade', 'sqft_above', 'sqft_basement', 'yr_built', 'lat', 'long']
    
    # Sidebar para configuración
    st.sidebar.markdown("### 🎛️ Configuración del Análisis")
    analysis_type = st.sidebar.selectbox(
        "Tipo de Análisis:",
        ["📈 Correlaciones", "🔍 Regresión", "🎯 Segmentación", "📐 Componentes"]
    )
    
    sample_size = st.sidebar.slider("Tamaño de Muestra", 1000, min(10000, len(df)), 5000)
    
    # =================== SECCIÓN 1: CORRELACIONES ===================
    if analysis_type == "📈 Correlaciones":
        show_correlation_analysis(df, numeric_cols)
    
    # =================== SECCIÓN 2: REGRESIÓN ===================
    elif analysis_type == "🔍 Regresión":
        show_regression_analysis(df, numeric_cols, sample_size)
    
    # =================== SECCIÓN 3: SEGMENTACIÓN ===================
    elif analysis_type == "🎯 Segmentación":
        show_segmentation_analysis(df)
    
    # =================== SECCIÓN 4: COMPONENTES ===================
    elif analysis_type == "📐 Componentes":
        show_component_analysis(df, numeric_cols)

def show_correlation_analysis(df, numeric_cols):
    """Análisis de correlaciones profesional"""
    
    st.subheader("🔗 Análisis de Correlaciones")
    
    # Calcular correlaciones
    corr_matrix = df[numeric_cols].corr()
    
    # Layout en tres columnas
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        # Matriz de correlación interactiva mejorada
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        masked_corr = np.ma.array(corr_matrix, mask=mask)
        
        fig_corr = px.imshow(masked_corr, 
                            text_auto='.2f', 
                            aspect="auto",
                            color_continuous_scale='RdBu_r',
                            title="Matriz de Correlación (Triangular Superior)",
                            zmin=-1, zmax=1)
        
        fig_corr.update_layout(
            height=500,
            title_font_size=16,
            font_size=10
        )
        fig_corr.update_xaxes(tickangle=45)
        st.plotly_chart(fig_corr, use_container_width=True)
    
    with col2:
        # Top correlaciones positivas con precio
        st.markdown("##### 📈 Correlaciones Positivas")
        price_corr = corr_matrix['price'].sort_values(ascending=False)[1:8]
        positive_corr = price_corr[price_corr > 0]
        
        for var, corr in positive_corr.items():
            color = "🟢" if corr > 0.5 else "🟡" if corr > 0.3 else "🟠"
            st.metric(
                label=f"{color} {var}",
                value=f"{corr:.3f}",
                delta=f"{corr*100:.1f}%"
            )
    
    with col3:
        # Top correlaciones negativas con precio
        st.markdown("##### 📉 Correlaciones Negativas")
        negative_corr = corr_matrix['price'][corr_matrix['price'] < 0].sort_values()[:5]
        
        if len(negative_corr) > 0:
            for var, corr in negative_corr.items():
                color = "🔴" if corr < -0.3 else "🟠"
                st.metric(
                    label=f"{color} {var}",
                    value=f"{corr:.3f}",
                    delta=f"{abs(corr)*100:.1f}%"
                )
        else:
            st.info("No hay correlaciones negativas significativas")
    
    # Gráfico de red de correlaciones
    st.subheader("🕸️ Red de Correlaciones Fuertes")
    
    # Encontrar correlaciones fuertes
    strong_corr = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            var1, var2 = corr_matrix.columns[i], corr_matrix.columns[j]
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.4:  # Correlaciones moderadas a fuertes
                strong_corr.append({
                    'Variable 1': var1,
                    'Variable 2': var2,
                    'Correlación': round(corr_val, 3),
                    'Tipo': 'Positiva' if corr_val > 0 else 'Negativa',
                    'Fuerza': 'Muy Fuerte' if abs(corr_val) > 0.7 else
                             'Fuerte' if abs(corr_val) > 0.5 else 'Moderada'
                })
    
    if strong_corr:
        strong_corr_df = pd.DataFrame(strong_corr).sort_values('Correlación', key=abs, ascending=False)
        
        col4, col5 = st.columns([2, 1])
        
        with col4:
            # Tabla interactiva
            st.dataframe(
                strong_corr_df,
                column_config={
                    "Correlación": st.column_config.ProgressColumn(
                        "Correlación",
                        help="Fuerza de la correlación",
                        min_value=-1.0,
                        max_value=1.0,
                    ),
                },
                hide_index=True,
                use_container_width=True
            )
        
        with col5:
            # Distribución de correlaciones
            fig_dist = px.histogram(
                strong_corr_df, x='Correlación',
                title="Distribución de Correlaciones",
                nbins=15,
                color_discrete_sequence=['skyblue']
            )
            fig_dist.update_layout(height=300)
            st.plotly_chart(fig_dist, use_container_width=True)

def show_regression_analysis(df, numeric_cols, sample_size):
    """Análisis de regresión avanzado"""
    
    st.subheader("📈 Análisis de Regresión Multivariado")
    
    # Configuración de variables
    col1, col2, col3 = st.columns(3)
    
    with col1:
        x_var = st.selectbox("🎯 Variable Independiente (X):", 
                            numeric_cols, index=3, key='reg_x')
    
    with col2:
        y_var = st.selectbox("🎯 Variable Dependiente (Y):", 
                            numeric_cols, index=0, key='reg_y')
    
    with col3:
        stratify_var = st.selectbox("🎨 Estratificar por:", 
                                   ['Ninguno', 'region', 'waterfront', 'grade', 'condition'],
                                   key='reg_strat')
    
    # Muestra para análisis
    df_sample = df.sample(n=sample_size, random_state=42)
    
    # Crear subplots para análisis múltiple
    if stratify_var != 'Ninguno':
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Regresión Principal', 'Residuos vs Predicciones', 
                           'Distribución Residuos', 'Regresión por Estratos'],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
    else:
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Regresión Principal', 'Residuos vs Predicciones', 
                           'Distribución Residuos', 'Q-Q Plot'],
        )
    
    # Regresión principal
    correlation = df_sample[x_var].corr(df_sample[y_var])
    slope, intercept, r_value, p_value, std_err = stats.linregress(df_sample[x_var], df_sample[y_var])
    
    # Datos para línea de regresión
    x_range = np.linspace(df_sample[x_var].min(), df_sample[x_var].max(), 100)
    y_pred = slope * x_range + intercept
    
    # Scatter plot principal
    fig.add_trace(
        go.Scatter(x=df_sample[x_var], y=df_sample[y_var],
                  mode='markers', name='Datos',
                  marker=dict(size=4, opacity=0.6)),
        row=1, col=1
    )
    
    # Línea de regresión
    fig.add_trace(
        go.Scatter(x=x_range, y=y_pred,
                  mode='lines', name=f'Regresión (R²={r_value**2:.3f})',
                  line=dict(color='red', width=2)),
        row=1, col=1
    )
    
    # Análisis de residuos
    y_sample_pred = slope * df_sample[x_var] + intercept
    residuals = df_sample[y_var] - y_sample_pred
    
    # Residuos vs predicciones
    fig.add_trace(
        go.Scatter(x=y_sample_pred, y=residuals,
                  mode='markers', name='Residuos',
                  marker=dict(size=4, opacity=0.6, color='green')),
        row=1, col=2
    )
    
    # Línea horizontal en 0
    fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=2)
    
    # Distribución de residuos
    fig.add_trace(
        go.Histogram(x=residuals, name='Dist. Residuos', 
                    nbinsx=30, opacity=0.7,
                    marker_color='orange'),
        row=2, col=1
    )
    
    # Cuarto gráfico según estratificación
    if stratify_var != 'Ninguno':
        # Regresión por estratos
        unique_strats = df_sample[stratify_var].unique()[:5]  # Max 5 estratos
        colors = px.colors.qualitative.Set1
        
        for i, strat in enumerate(unique_strats):
            subset = df_sample[df_sample[stratify_var] == strat]
            if len(subset) > 10:  # Solo si hay suficientes datos
                fig.add_trace(
                    go.Scatter(x=subset[x_var], y=subset[y_var],
                              mode='markers', name=f'{stratify_var}={strat}',
                              marker=dict(color=colors[i % len(colors)], size=4)),
                    row=2, col=2
                )
    else:
        # Q-Q Plot aproximado
        sorted_residuals = np.sort(residuals)
        theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(sorted_residuals)))
        
        fig.add_trace(
            go.Scatter(x=theoretical_quantiles, y=sorted_residuals,
                      mode='markers', name='Q-Q Plot',
                      marker=dict(size=4, color='purple')),
            row=2, col=2
        )
        
        # Línea diagonal ideal
        fig.add_trace(
            go.Scatter(x=theoretical_quantiles, y=theoretical_quantiles * np.std(residuals),
                      mode='lines', name='Línea Ideal',
                      line=dict(color='red', dash='dash')),
            row=2, col=2
        )
    
    fig.update_layout(height=800, title_text="Análisis de Regresión Completo")
    st.plotly_chart(fig, use_container_width=True)
    
    # Métricas de regresión
    st.subheader("📊 Estadísticas de Regresión")
    col4, col5, col6, col7 = st.columns(4)
    
    with col4:
        st.metric("Correlación (r)", f"{correlation:.4f}")
    with col5:
        st.metric("R² (Coef. Determinación)", f"{r_value**2:.4f}")
    with col6:
        st.metric("P-valor", f"{p_value:.2e}" if p_value < 0.001 else f"{p_value:.4f}")
    with col7:
        st.metric("Error Estándar", f"{std_err:.4f}")
    
    # Interpretación automática
    st.subheader("💡 Interpretación")
    
    interpretation = ""
    if abs(correlation) > 0.7:
        interpretation += "🟢 **Correlación muy fuerte** "
    elif abs(correlation) > 0.5:
        interpretation += "🟡 **Correlación fuerte** "
    elif abs(correlation) > 0.3:
        interpretation += "🟠 **Correlación moderada** "
    else:
        interpretation += "🔴 **Correlación débil** "
    
    interpretation += f"({'positiva' if correlation > 0 else 'negativa'}). "
    
    if p_value < 0.001:
        interpretation += "**Altamente significativa** (p < 0.001)."
    elif p_value < 0.05:
        interpretation += "**Estadísticamente significativa** (p < 0.05)."
    else:
        interpretation += "**No estadísticamente significativa** (p ≥ 0.05)."
    
    st.markdown(interpretation)

def show_segmentation_analysis(df):
    """Análisis de segmentación avanzado"""
    
    st.subheader("🎯 Análisis de Segmentación Avanzado")
    
    # Crear segmentos de precio automáticamente
    df_analysis = df.copy()
    df_analysis['price_segment'] = pd.qcut(df['price'], q=4, 
                                          labels=['Económico', 'Medio-Bajo', 'Medio-Alto', 'Premium'])
    
    # Layout principal
    tab1, tab2, tab3 = st.tabs(["📊 Por Segmentos", "🗺️ Geográfico", "📈 Temporal"])
    
    with tab1:
        show_segment_analysis(df_analysis)
    
    with tab2:
        show_geographic_analysis(df_analysis)
    
    with tab3:
        show_temporal_segmentation(df_analysis)

def show_segment_analysis(df_analysis):
    """Análisis por segmentos de precio"""
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Características por segmento
        segment_chars = df_analysis.groupby('price_segment')[
            ['sqft_living', 'bedrooms', 'bathrooms', 'grade', 'waterfront']
        ].mean().round(2)
        
        fig_chars = px.bar(
            segment_chars.reset_index(),
            x='price_segment',
            y=['sqft_living', 'bedrooms', 'bathrooms'],
            title="Características Promedio por Segmento",
            barmode='group'
        )
        st.plotly_chart(fig_chars, use_container_width=True)
    
    with col2:
        # Distribución de segmentos
        segment_dist = df_analysis['price_segment'].value_counts()
        
        fig_pie = px.pie(
            values=segment_dist.values,
            names=segment_dist.index,
            title="Distribución de Segmentos de Precio"
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    # Heatmap de características
    st.subheader("🔥 Mapa de Calor - Características por Segmento")
    
    heatmap_data = df_analysis.groupby('price_segment')[
        ['bedrooms', 'bathrooms', 'sqft_living', 'grade', 'view', 'condition']
    ].mean()
    
    # Normalizar para mejor visualización
    heatmap_normalized = (heatmap_data - heatmap_data.mean()) / heatmap_data.std()
    
    fig_heatmap = px.imshow(
        heatmap_normalized.T,
        text_auto='.2f',
        color_continuous_scale='RdYlBu_r',
        title="Características Normalizadas por Segmento de Precio",
        aspect="auto"
    )
    fig_heatmap.update_layout(height=400)
    st.plotly_chart(fig_heatmap, use_container_width=True)

def show_geographic_analysis(df_analysis):
    """Análisis geográfico por segmentos"""
    
    # Distribución geográfica de segmentos
    geo_segment = df_analysis.groupby(['region', 'price_segment']).size().reset_index(name='count')
    
    fig_geo = px.bar(
        geo_segment,
        x='region',
        y='count',
        color='price_segment',
        title="Distribución de Segmentos por Región",
        barmode='stack'
    )
    fig_geo.update_layout(xaxis_tickangle=-45, height=500)
    st.plotly_chart(fig_geo, use_container_width=True)
    
    # Mapa de calor geográfico
    col3, col4 = st.columns(2)
    
    with col3:
        region_price = df_analysis.groupby('region')['price'].mean().sort_values(ascending=False)
        
        fig_region = px.bar(
            x=region_price.values,
            y=region_price.index,
            orientation='h',
            title="Precio Promedio por Región",
            color=region_price.values,
            color_continuous_scale='viridis'
        )
        st.plotly_chart(fig_region, use_container_width=True)
    
    with col4:
        # Scatter geográfico
        fig_scatter = px.scatter(
            df_analysis.sample(n=min(3000, len(df_analysis))),
            x='long', y='lat',
            color='price_segment',
            title="Distribución Geográfica de Segmentos",
            size='sqft_living',
            hover_data=['price', 'region']
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

def show_temporal_segmentation(df_analysis):
    """Análisis temporal por segmentos"""
    
    # Serie temporal por segmentos
    temporal_data = df_analysis.groupby([
        df_analysis['date'].dt.to_period('M'), 'price_segment'
    ])['price'].mean().reset_index()
    temporal_data['date'] = temporal_data['date'].dt.to_timestamp()
    
    fig_temporal = px.line(
        temporal_data,
        x='date',
        y='price',
        color='price_segment',
        title="Evolución Temporal de Precios por Segmento",
        markers=True
    )
    fig_temporal.update_layout(height=500)
    st.plotly_chart(fig_temporal, use_container_width=True)
    
    # Análisis estacional por segmentos
    seasonal_data = df_analysis.groupby([
        df_analysis['date'].dt.month, 'price_segment'
    ])['price'].mean().reset_index()
    seasonal_data['month_name'] = seasonal_data['date'].map({
        1:'Ene', 2:'Feb', 3:'Mar', 4:'Abr', 5:'May', 6:'Jun',
        7:'Jul', 8:'Ago', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dic'
    })
    
    fig_seasonal = px.bar(
        seasonal_data,
        x='month_name',
        y='price',
        color='price_segment',
        title="Variación Estacional por Segmento",
        barmode='group'
    )
    st.plotly_chart(fig_seasonal, use_container_width=True)

def show_component_analysis(df, numeric_cols):
    """Análisis de componentes y relaciones complejas"""
    
    st.subheader("📐 Análisis de Componentes y Relaciones")
    
    # Análisis de multicolinealidad
    st.subheader("🔍 Análisis de Multicolinealidad")
    
    corr_matrix = df[numeric_cols].corr()
    
    # Encontrar pares con alta multicolinealidad
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            var1, var2 = corr_matrix.columns[i], corr_matrix.columns[j]
            corr_val = abs(corr_matrix.iloc[i, j])
            if corr_val > 0.8:  # Alta multicolinealidad
                high_corr_pairs.append({
                    'Variable 1': var1,
                    'Variable 2': var2,
                    'Correlación': round(corr_matrix.iloc[i, j], 4),
                    'Multicolinealidad': 'Alta' if corr_val > 0.9 else 'Moderada'
                })
    
    if high_corr_pairs:
        st.warning("⚠️ Variables con alta multicolinealidad detectadas:")
        high_corr_df = pd.DataFrame(high_corr_pairs)
        st.dataframe(high_corr_df, hide_index=True, use_container_width=True)
    else:
        st.success("✅ No se detectó multicolinealidad alta entre variables")
    
    # Matriz de distancias
    col5, col6 = st.columns(2)
    
    with col5:
        # Dendrograma simulado con clustering de variables
        distance_matrix = 1 - abs(corr_matrix)
        
        fig_dist = px.imshow(
            distance_matrix,
            text_auto='.2f',
            color_continuous_scale='viridis_r',
            title="Matriz de Distancias (1 - |correlación|)"
        )
        fig_dist.update_layout(height=400)
        st.plotly_chart(fig_dist, use_container_width=True)
    
    with col6:
        # Variables más importantes (por varianza explicada)
        price_corr_abs = abs(corr_matrix['price']).sort_values(ascending=False)[1:8]
        
        fig_importance = px.bar(
            x=price_corr_abs.values,
            y=price_corr_abs.index,
            orientation='h',
            title="Importancia de Variables (|correlación| con precio)",
            color=price_corr_abs.values,
            color_continuous_scale='plasma'
        )
        fig_importance.update_layout(height=400)
        st.plotly_chart(fig_importance, use_container_width=True)
    
    # Resumen estadístico avanzado
    st.subheader("📈 Resumen Estadístico Multivariado")
    
    summary_stats = df[numeric_cols].describe().round(2)
    
    # Agregar estadísticos adicionales
    additional_stats = pd.DataFrame({
        col: {
            'skewness': df[col].skew(),
            'kurtosis': df[col].kurtosis(),
            'cv': df[col].std() / df[col].mean() if df[col].mean() != 0 else 0
        } for col in numeric_cols
    }).T
    
    combined_stats = pd.concat([summary_stats.T, additional_stats], axis=1)
    
    st.dataframe(combined_stats, use_container_width=True)