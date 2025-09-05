import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from scipy import stats
import plotly.figure_factory as ff

def show_categorical_analysis(df):
    """Análisis profesional y completo de variables categóricas"""
    
    # Header profesional
    st.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 1.5rem; border-radius: 15px; margin-bottom: 2rem; color: white;'>
        <h1 style='margin: 0; font-size: 2.2rem; font-weight: bold;'>🏷️ Análisis Categórico</h1>
        <p style='margin: 0.5rem 0 0 0; font-size: 1.1rem; opacity: 0.9;'>
            Análisis descriptivo completo y pruebas estadísticas para variables categóricas
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Variables categóricas con interpretaciones mejoradas
    categorical_vars = {
        'waterfront': {
            'name': 'Frente al Agua',
            'description': 'Propiedades con vista al mar/lago',
            'type': 'binaria'
        },
        'view': {
            'name': 'Calidad de Vista',
            'description': 'Escala de 0-4 de calidad de vista',
            'type': 'ordinal'
        },
        'condition': {
            'name': 'Estado de la Propiedad',
            'description': 'Condición física de la vivienda (1-5)',
            'type': 'ordinal'
        },
        'grade': {
            'name': 'Calidad de Construcción',
            'description': 'Calidad arquitectónica y construcción',
            'type': 'ordinal'
        },
        'region': {
            'name': 'Región Geográfica',
            'description': 'Zona geográfica en King County',
            'type': 'nominal'
        },
        'price_category': {
            'name': 'Categoría de Precio',
            'description': 'Segmento de mercado por precio',
            'type': 'ordinal'
        },
        'size_category': {
            'name': 'Categoría de Tamaño',
            'description': 'Clasificación por área de vivienda',
            'type': 'ordinal'
        }
    }
    
    # Sidebar para configuración
    st.sidebar.markdown("### 🎛️ Configuración del Análisis")
    
    selected_var = st.sidebar.selectbox(
        "Variable Categórica:",
        list(categorical_vars.keys()),
        format_func=lambda x: f"{categorical_vars[x]['name']} ({categorical_vars[x]['type']})"
    )
    
    analysis_depth = st.sidebar.radio(
        "Profundidad del Análisis:",
        ["📊 Básico", "📈 Avanzado", "🔬 Completo"]
    )
    
    show_tests = st.sidebar.checkbox("Mostrar Tests Estadísticos", value=True)
    
    # Información de la variable seleccionada
    var_info = categorical_vars[selected_var]
    st.info(f"📋 **{var_info['name']}**: {var_info['description']} (Tipo: {var_info['type']})")
    
    # Navegación por tabs para mejor organización
    if analysis_depth == "📊 Básico":
        show_basic_analysis(df, selected_var, var_info)
    elif analysis_depth == "📈 Avanzado":
        show_advanced_analysis(df, selected_var, var_info, show_tests)
    else:  # Completo
        show_complete_analysis(df, selected_var, var_info, show_tests)

def show_basic_analysis(df, selected_var, var_info):
    """Análisis básico de frecuencias y distribuciones"""
    
    st.subheader("📊 Análisis Básico de Frecuencias")
    
    # Verificar si la variable existe
    if selected_var not in df.columns:
        st.error(f"La variable '{selected_var}' no existe en el dataset")
        return
    
    # Layout principal
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        # Tabla de frecuencias mejorada
        st.markdown("##### 📋 Tabla de Frecuencias")
        
        freq_table = df[selected_var].value_counts().reset_index()
        freq_table.columns = ['Categoría', 'Frecuencia']
        freq_table['Porcentaje'] = (freq_table['Frecuencia'] / len(df) * 100).round(2)
        freq_table['Freq_Acumulada'] = freq_table['Frecuencia'].cumsum()
        freq_table['Porc_Acumulado'] = (freq_table['Freq_Acumulada'] / len(df) * 100).round(2)
        
        # Añadir barra de progreso visual para porcentajes
        st.dataframe(
            freq_table,
            column_config={
                "Porcentaje": st.column_config.ProgressColumn(
                    "Porcentaje %",
                    help="Porcentaje del total",
                    min_value=0,
                    max_value=100,
                ),
            },
            hide_index=True,
            use_container_width=True
        )
    
    with col2:
        # Métricas clave
        st.markdown("##### 📊 Estadísticas Descriptivas")
        
        n_categories = len(freq_table)
        most_common = str(freq_table.iloc[0]['Categoría'])
        max_freq = freq_table.iloc[0]['Frecuencia']
        entropy = calculate_entropy(df[selected_var])
        
        st.metric("Total Categorías", n_categories)
        st.metric("Categoría Más Común", most_common)
        st.metric("Frecuencia Máxima", f"{max_freq:,}")
        st.metric("Entropía (Diversidad)", f"{entropy:.3f}")
        
        # Índice de diversidad
        if n_categories > 1:
            diversity_idx = 1 - (freq_table['Frecuencia'] ** 2).sum() / (len(df) ** 2)
            st.metric("Índice de Diversidad", f"{diversity_idx:.3f}")
    
    with col3:
        # Gráfico de dona mejorado
        st.markdown("##### 🍩 Distribución de Categorías")
        
        fig_donut = px.pie(
            freq_table, 
            values='Frecuencia', 
            names='Categoría',
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        
        fig_donut.update_traces(
            textposition='inside', 
            textinfo='percent+label',
            hovertemplate='<b>%{label}</b><br>Cantidad: %{value}<br>Porcentaje: %{percent}<extra></extra>'
        )
        
        fig_donut.update_layout(
            height=350,
            showlegend=False,
            font_size=10
        )
        
        st.plotly_chart(fig_donut, use_container_width=True)
    
    # Segunda fila: Visualizaciones
    st.subheader("📊 Visualizaciones de Distribución")
    
    col4, col5 = st.columns(2)
    
    with col4:
        # Gráfico de barras horizontal con colores
        fig_bar = px.bar(
            freq_table, 
            y='Categoría', 
            x='Frecuencia',
            orientation='h',
            title=f'Distribución de {var_info["name"]}',
            color='Frecuencia',
            color_continuous_scale='viridis',
            text='Frecuencia'
        )
        
        fig_bar.update_traces(texttemplate='%{text}', textposition='outside')
        fig_bar.update_layout(
            height=400,
            showlegend=False,
            yaxis={'categoryorder':'total ascending'}
        )
        
        st.plotly_chart(fig_bar, use_container_width=True)
    
    with col5:
        # Gráfico de frecuencias acumuladas
        fig_cumulative = go.Figure()
        
        fig_cumulative.add_trace(go.Scatter(
            x=freq_table['Categoría'],
            y=freq_table['Porc_Acumulado'],
            mode='lines+markers',
            name='% Acumulado',
            line=dict(color='red', width=3),
            marker=dict(size=8)
        ))
        
        fig_cumulative.add_trace(go.Bar(
            x=freq_table['Categoría'],
            y=freq_table['Porcentaje'],
            name='% Individual',
            opacity=0.7,
            yaxis='y2'
        ))
        
        fig_cumulative.update_layout(
            title='Distribución Individual vs Acumulada',
            xaxis_title='Categoría',
            yaxis=dict(title='% Acumulado', side='left'),
            yaxis2=dict(title='% Individual', side='right', overlaying='y'),
            height=400,
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_cumulative, use_container_width=True)

def show_advanced_analysis(df, selected_var, var_info, show_tests):
    """Análisis avanzado con relaciones y comparaciones"""
    
    st.subheader("📈 Análisis Avanzado y Relaciones")
    
    # Análisis de relación con precio
    st.subheader("💰 Relación con Precio de Vivienda")
    
    # Layout para análisis de precios
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Box plot mejorado
        fig_box = px.box(
            df, 
            x=selected_var, 
            y='price',
            title=f'Distribución de Precios por {var_info["name"]}',
            color=selected_var,
            points="outliers"
        )
        
        fig_box.update_layout(
            showlegend=False,
            xaxis_tickangle=-45,
            height=450
        )
        
        st.plotly_chart(fig_box, use_container_width=True)
    
    with col2:
        # Violin plot con estadísticas
        fig_violin = px.violin(
            df, 
            x=selected_var, 
            y='price',
            title=f'Densidad de Precios por {var_info["name"]}',
            color=selected_var,
            box=True
        )
        
        fig_violin.update_layout(
            showlegend=False,
            xaxis_tickangle=-45,
            height=450
        )
        
        st.plotly_chart(fig_violin, use_container_width=True)
    
    with col3:
        # Estadísticas detalladas por categoría
        st.markdown("##### 🎯 Estadísticas por Categoría")
        
        price_stats = df.groupby(selected_var)['price'].agg([
            'count', 'mean', 'median', 'std', 'min', 'max'
        ]).round(0)
        
        price_stats.columns = ['N', 'Media', 'Mediana', 'Desv_Est', 'Mín', 'Máx']
        
        # Formatear como moneda
        money_cols = ['Media', 'Mediana', 'Desv_Est', 'Mín', 'Máx']
        for col in money_cols:
            price_stats[col] = price_stats[col].apply(lambda x: f"${x:,.0f}")
        
        st.dataframe(price_stats, use_container_width=True)
        
        # Coeficiente de variación por categoría
        cv_by_cat = df.groupby(selected_var)['price'].apply(
            lambda x: x.std() / x.mean() if x.mean() != 0 else 0
        ).round(3)
        
        st.markdown("##### 📊 Coef. Variación por Categoría")
        for cat, cv in cv_by_cat.items():
            color = "🔴" if cv > 0.5 else "🟡" if cv > 0.3 else "🟢"
            st.metric(f"{color} {cat}", f"{cv:.3f}")
    
    # Tests estadísticos si está habilitado
    if show_tests:
        show_statistical_tests(df, selected_var, var_info)
    
    # Análisis multivariado
    show_multivariate_categorical(df, selected_var, var_info)

def show_complete_analysis(df, selected_var, var_info, show_tests):
    """Análisis completo con todas las funcionalidades"""
    
    # Mostrar análisis básico y avanzado
    show_advanced_analysis(df, selected_var, var_info, show_tests)
    
    # Análisis temporal si hay fechas
    if 'date' in df.columns:
        show_temporal_categorical_analysis(df, selected_var, var_info)
    
    # Análisis geográfico detallado
    if selected_var == 'region':
        show_geographic_detailed_analysis(df)
    
    # Análisis de segmentación cruzada
    show_cross_segmentation_analysis(df, selected_var, var_info)

def show_statistical_tests(df, selected_var, var_info):
    """Tests estadísticos para variables categóricas"""
    
    st.subheader("🔬 Tests Estadísticos")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Test ANOVA para comparación de medias
        st.markdown("##### 📊 ANOVA - Comparación de Medias")
        
        groups = [group['price'].values for name, group in df.groupby(selected_var)]
        
        try:
            f_stat, p_value_anova = stats.f_oneway(*groups)
            
            st.metric("Estadístico F", f"{f_stat:.4f}")
            st.metric("P-valor ANOVA", f"{p_value_anova:.2e}" if p_value_anova < 0.001 else f"{p_value_anova:.4f}")
            
            # Interpretación
            if p_value_anova < 0.001:
                st.success("🟢 **Altamente significativo** - Las medias difieren significativamente entre categorías")
            elif p_value_anova < 0.05:
                st.success("🟡 **Significativo** - Existe diferencia significativa entre medias")
            else:
                st.warning("🔴 **No significativo** - No hay diferencia significativa entre medias")
                
        except Exception as e:
            st.error(f"Error en ANOVA: {e}")
    
    with col2:
        # Test de Kruskal-Wallis (no paramétrico)
        st.markdown("##### 🔄 Kruskal-Wallis - Test No Paramétrico")
        
        try:
            h_stat, p_value_kw = stats.kruskal(*groups)
            
            st.metric("Estadístico H", f"{h_stat:.4f}")
            st.metric("P-valor K-W", f"{p_value_kw:.2e}" if p_value_kw < 0.001 else f"{p_value_kw:.4f}")
            
            # Interpretación
            if p_value_kw < 0.001:
                st.success("🟢 **Altamente significativo** - Las distribuciones difieren significativamente")
            elif p_value_kw < 0.05:
                st.success("🟡 **Significativo** - Existe diferencia significativa entre distribuciones")
            else:
                st.warning("🔴 **No significativo** - No hay diferencia significativa entre distribuciones")
                
        except Exception as e:
            st.error(f"Error en Kruskal-Wallis: {e}")
    
    # Test de normalidad por grupos
    st.markdown("##### 📈 Test de Normalidad por Categoría (Shapiro-Wilk)")
    
    normality_results = []
    for cat in df[selected_var].unique():
        subset = df[df[selected_var] == cat]['price']
        if len(subset) >= 3:  # Mínimo para Shapiro-Wilk
            sample = subset.sample(n=min(5000, len(subset)))  # Límite para performance
            stat, p_val = stats.shapiro(sample)
            normality_results.append({
                'Categoría': cat,
                'Estadístico': round(stat, 4),
                'P-valor': f"{p_val:.2e}" if p_val < 0.001 else f"{p_val:.4f}",
                'Normal': 'Sí' if p_val > 0.05 else 'No'
            })
    
    if normality_results:
        norm_df = pd.DataFrame(normality_results)
        st.dataframe(norm_df, hide_index=True, use_container_width=True)

def show_multivariate_categorical(df, selected_var, var_info):
    """Análisis multivariado con otras variables"""
    
    st.subheader("🔗 Análisis Multivariado")
    
    # Relación con otras variables categóricas
    other_cats = ['waterfront', 'view', 'condition', 'grade', 'region']
    other_cats = [cat for cat in other_cats if cat != selected_var and cat in df.columns]
    
    if other_cats:
        col1, col2 = st.columns(2)
        
        with col1:
            cross_var = st.selectbox(
                "Variable para análisis cruzado:",
                other_cats,
                format_func=lambda x: x.replace('_', ' ').title()
            )
            
            # Tabla de contingencia
            contingency = pd.crosstab(df[selected_var], df[cross_var], margins=True)
            
            st.markdown(f"##### 📊 Tabla de Contingencia: {selected_var} vs {cross_var}")
            st.dataframe(contingency, use_container_width=True)
            
            # Chi-cuadrado
            try:
                chi2, p_val, dof, expected = stats.chi2_contingency(contingency.iloc[:-1, :-1])
                
                st.markdown("##### 🧮 Test Chi-Cuadrado")
                st.metric("Chi-cuadrado", f"{chi2:.4f}")
                st.metric("P-valor", f"{p_val:.2e}" if p_val < 0.001 else f"{p_val:.4f}")
                st.metric("Grados de libertad", dof)
                
                if p_val < 0.05:
                    st.success("🟢 **Asociación significativa** entre variables")
                else:
                    st.warning("🔴 **No hay asociación significativa** entre variables")
                    
            except Exception as e:
                st.error(f"Error en Chi-cuadrado: {e}")
        
        with col2:
            # Heatmap de la tabla de contingencia
            fig_heatmap = px.imshow(
                contingency.iloc[:-1, :-1],
                text_auto=True,
                color_continuous_scale='blues',
                title=f'Mapa de Calor: {selected_var} vs {cross_var}'
            )
            
            fig_heatmap.update_layout(height=400)
            st.plotly_chart(fig_heatmap, use_container_width=True)

def show_temporal_categorical_analysis(df, selected_var, var_info):
    """Análisis temporal de variables categóricas"""
    
    st.subheader("📅 Análisis Temporal")
    
    # Evolución temporal de categorías
    temporal_data = df.groupby([
        df['date'].dt.to_period('M'), selected_var
    ]).size().reset_index(name='count')
    
    temporal_data['date'] = temporal_data['date'].dt.to_timestamp()
    
    fig_temporal = px.line(
        temporal_data,
        x='date',
        y='count',
        color=selected_var,
        title=f'Evolución Temporal de {var_info["name"]}',
        markers=True
    )
    
    fig_temporal.update_layout(height=500)
    st.plotly_chart(fig_temporal, use_container_width=True)
    
    # Análisis estacional
    seasonal_data = df.groupby([
        df['date'].dt.month, selected_var
    ]).size().reset_index(name='count')
    
    seasonal_data['month_name'] = seasonal_data['date'].map({
        1:'Ene', 2:'Feb', 3:'Mar', 4:'Abr', 5:'May', 6:'Jun',
        7:'Jul', 8:'Ago', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dic'
    })
    
    fig_seasonal = px.bar(
        seasonal_data,
        x='month_name',
        y='count',
        color=selected_var,
        title=f'Distribución Estacional de {var_info["name"]}',
        barmode='group'
    )
    
    st.plotly_chart(fig_seasonal, use_container_width=True)

def show_geographic_detailed_analysis(df):
    """Análisis geográfico detallado para región"""
    
    st.subheader("🗺️ Análisis Geográfico Detallado")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Mapa de características por región
        region_analysis = df.groupby('region').agg({
            'price': 'mean',
            'sqft_living': 'mean',
            'grade': 'mean',
            'waterfront': 'mean'
        }).round(2)
        
        # Normalizar para mejor visualización
        region_normalized = (region_analysis - region_analysis.mean()) / region_analysis.std()
        
        fig_heatmap = px.imshow(
            region_normalized.T, 
            text_auto='.2f',
            color_continuous_scale='RdBu_r',
            title="Características Normalizadas por Región",
            aspect="auto"
        )
        
        fig_heatmap.update_layout(height=400)
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    with col2:
        # Top códigos postales por región
        st.markdown("##### 📍 Top Códigos Postales por Región")
        
        selected_region = st.selectbox(
            "Selecciona región:",
            df['region'].unique()
        )
        
        region_zipcodes = df[df['region'] == selected_region]['zipcode'].value_counts().head(10)
        
        zipcode_data = []
        for zipcode, count in region_zipcodes.items():
            avg_price = df[df['zipcode'] == zipcode]['price'].mean()
            zipcode_data.append({
                'Código Postal': zipcode,
                'Ventas': count,
                'Precio Promedio': f"${avg_price:,.0f}"
            })
        
        zipcode_df = pd.DataFrame(zipcode_data)
        st.dataframe(zipcode_df, hide_index=True, use_container_width=True)

def show_cross_segmentation_analysis(df, selected_var, var_info):
    """Análisis de segmentación cruzada"""
    
    st.subheader("🎯 Segmentación Cruzada Avanzada")
    
    # Crear segmentos de precio si no existen
    if 'price_segment' not in df.columns:
        df['price_segment'] = pd.qcut(df['price'], q=4, 
                                     labels=['Económico', 'Medio-Bajo', 'Medio-Alto', 'Premium'])
    
    # Análisis cruzado con segmentos de precio
    cross_analysis = pd.crosstab(df[selected_var], df['price_segment'], normalize='index') * 100
    
    fig_cross = px.imshow(
        cross_analysis,
        text_auto='.1f',
        color_continuous_scale='viridis',
        title=f'Distribución de Segmentos de Precio por {var_info["name"]} (%)',
        aspect="auto"
    )
    
    fig_cross.update_layout(height=400)
    st.plotly_chart(fig_cross, use_container_width=True)
    
    # Análisis de concentración
    st.markdown("##### 📊 Índices de Concentración")
    
    concentration_metrics = []
    for cat in df[selected_var].unique():
        subset = df[df[selected_var] == cat]['price_segment']
        # Índice de Herfindahl-Hirschman
        proportions = subset.value_counts(normalize=True)
        hhi = (proportions ** 2).sum()
        
        concentration_metrics.append({
            'Categoría': cat,
            'Índice HHI': round(hhi, 4),
            'Interpretación': 'Alta concentración' if hhi > 0.5 else 
                            'Concentración moderada' if hhi > 0.25 else 'Baja concentración'
        })
    
    conc_df = pd.DataFrame(concentration_metrics)
    st.dataframe(conc_df, hide_index=True, use_container_width=True)

def calculate_entropy(series):
    """Calcular entropía de una serie categórica"""
    proportions = series.value_counts(normalize=True)
    entropy = -np.sum(proportions * np.log2(proportions))
    return entropy