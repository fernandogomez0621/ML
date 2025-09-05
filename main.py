import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import numpy as np
import os
import sys

# Agregar la carpeta de análisis al path
sys.path.append('house_analysis_artifacts')

# Importaciones de módulos
from univariado import show_univariate_analysis
from categorico import show_categorical_analysis  
from multivariado import show_multivariate_analysis
from mlflow import show_mlflow_analysis

st.set_page_config(
    page_title="House Sales Analysis Dashboard",
    page_icon="🏠",
    layout="wide"
)

@st.cache_data
def load_data():
    """Carga y prepara los datos con todas las columnas derivadas"""
    try:
        # Buscar el archivo data.csv en la carpeta house_analysis_artifacts
        data_path = os.path.join('house_analysis_artifacts', 'data.csv')
        if not os.path.exists(data_path):
            # Buscar en el directorio actual
            data_path = 'data.csv'
        
        df = pd.read_csv(data_path)
        
        # Convertir fecha
        df['date'] = pd.to_datetime(df['date'])
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['year_month'] = df['date'].dt.to_period('M')
        df['quarter'] = df['date'].dt.quarter
        df['day_of_week'] = df['date'].dt.dayofweek
        df['month_name'] = df['date'].dt.month_name()
        
        # Crear región basada en código postal (simplificado)
        def assign_region(zipcode):
            if zipcode < 98020:
                return 'North Seattle'
            elif zipcode < 98040:
                return 'Central Seattle'
            elif zipcode < 98060:
                return 'South Seattle'
            elif zipcode < 98080:
                return 'East Seattle'
            elif zipcode < 98120:
                return 'West Seattle'
            elif zipcode < 98140:
                return 'Downtown Seattle'
            elif zipcode < 98200:
                return 'North King County'
            else:
                return 'South King County'
        
        df['region'] = df['zipcode'].apply(assign_region)
        
        # Crear categorías de precio
        df['price_category'] = pd.cut(df['price'], 
                                    bins=[0, 300000, 500000, 750000, 1000000, float('inf')],
                                    labels=['Low', 'Medium-Low', 'Medium', 'High', 'Luxury'])
        
        # Crear categorías de área
        df['size_category'] = pd.cut(df['sqft_living'],
                                   bins=[0, 1500, 2500, 3500, float('inf')],
                                   labels=['Small', 'Medium', 'Large', 'Extra Large'])
        
        # Edad de la casa
        df['house_age'] = 2024 - df['yr_built']
        df['is_renovated'] = (df['yr_renovated'] > 0).astype(int)
        
        # Ratio útiles
        df['price_per_sqft'] = df['price'] / df['sqft_living']
        df['lot_to_living_ratio'] = df['sqft_lot'] / df['sqft_living']
        
        return df
    except Exception as e:
        st.error(f"Error al cargar los datos: {e}")
        return None

def main():
    st.title("🏠 House Sales Analysis Dashboard - King County")
    st.markdown("""
    <div style='background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); 
                padding: 1rem; border-radius: 10px; margin-bottom: 2rem;'>
        <h4 style='color: white; margin: 0;'>🎯 Análisis Completo de Ventas Inmobiliarias</h4>
        <p style='color: white; margin: 0; opacity: 0.9;'>
        Dashboard interactivo para análisis de precios, características y modelos ML
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Cargar datos
    df = load_data()
    if df is None:
        st.error("❌ No se pudo cargar el archivo 'data.csv'. Verifica que el archivo esté en el directorio correcto.")
        st.stop()
    
    st.success(f"✅ Datos cargados exitosamente: {df.shape[0]:,} registros con {df.shape[1]} columnas")
    
    # Sidebar para navegación
    st.sidebar.title("📊 Navegación")
    st.sidebar.markdown("---")
    
    page = st.sidebar.selectbox(
        "Selecciona el análisis:",
        ["🏠 Inicio", "📈 Análisis Univariado", "🏷️ Análisis Categórico", 
         "📊 Análisis Multivariado", "🤖 MLflow & Modelos"]
    )
    
    # Información del dataset en sidebar
    with st.sidebar.expander("📋 Info del Dataset", expanded=False):
        st.write(f"**Registros:** {df.shape[0]:,}")
        st.write(f"**Variables:** {df.shape[1]}")
        st.write(f"**Período:** {df['date'].min().strftime('%Y-%m-%d')} a {df['date'].max().strftime('%Y-%m-%d')}")
        st.write(f"**Precio Promedio:** ${df['price'].mean():,.0f}")
        st.write(f"**Regiones:** {df['region'].nunique()}")
    
    # Mostrar información de archivos disponibles
    artifacts_path = 'house_analysis_artifacts'
    if os.path.exists(artifacts_path):
        files = os.listdir(artifacts_path)
        model_files = [f for f in files if f.endswith(('.pkl', '.json', '.csv'))]
        if model_files:
            with st.sidebar.expander("📁 Archivos ML disponibles", expanded=False):
                for file in sorted(model_files):
                    st.write(f"✅ {file}")
    
    # Navegación
    if page == "🏠 Inicio":
        show_home(df)
    elif page == "📈 Análisis Univariado":
        show_univariate_analysis(df)
    elif page == "🏷️ Análisis Categórico":
        show_categorical_analysis(df)
    elif page == "📊 Análisis Multivariado":
        show_multivariate_analysis(df)
    elif page == "🤖 MLflow & Modelos":
        show_mlflow_analysis(df)

def show_home(df):
    """Página principal con resumen y series temporales profesionales"""
    
    # Métricas principales con diseño mejorado
    st.subheader("📊 Métricas Principales del Mercado")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        total_sales = len(df)
        avg_monthly = total_sales / df['year_month'].nunique()
        st.metric(
            label="🏠 Total Ventas", 
            value=f"{total_sales:,}",
            delta=f"{avg_monthly:.0f}/mes promedio"
        )
    
    with col2:
        mean_price = df['price'].mean()
        median_price = df['price'].median()
        st.metric(
            label="💰 Precio Promedio", 
            value=f"${mean_price:,.0f}",
            delta=f"{((mean_price-median_price)/median_price*100):+.1f}% vs mediana"
        )
    
    with col3:
        st.metric(
            label="🏘️ Precio Mediano", 
            value=f"${median_price:,.0f}",
            delta=f"Q1: ${df['price'].quantile(0.25):,.0f}"
        )
    
    with col4:
        waterfront_pct = (df['waterfront'].sum() / len(df)) * 100
        if df['waterfront'].sum() > 0:
            waterfront_avg_price = df[df['waterfront']==1]['price'].mean()
            regular_avg_price = df[df['waterfront']==0]['price'].mean()
            premium = ((waterfront_avg_price - regular_avg_price) / regular_avg_price * 100)
        else:
            premium = 0
        st.metric(
            label="🌊 % Waterfront", 
            value=f"{waterfront_pct:.1f}%",
            delta=f"+{premium:.0f}% precio premium" if premium > 0 else "N/A"
        )
    
    with col5:
        avg_sqft = df['sqft_living'].mean()
        price_per_sqft = df['price_per_sqft'].mean()
        st.metric(
            label="📏 Área Promedio", 
            value=f"{avg_sqft:,.0f} sqft",
            delta=f"${price_per_sqft:.0f}/sqft"
        )
    
    st.markdown("---")
    
    # Serie temporal mejorada
    st.subheader("📈 Análisis Temporal del Mercado Inmobiliario")
    
    # Preparar datos mensuales
    monthly_stats = df.groupby('year_month')['price'].agg([
        'mean', 'median', 'std', 'count', 'min', 'max'
    ]).reset_index()
    
    # Convertir period a timestamp para plotting
    monthly_stats['date'] = monthly_stats['year_month'].dt.to_timestamp()
    monthly_stats['upper'] = monthly_stats['mean'] + monthly_stats['std']
    monthly_stats['lower'] = monthly_stats['mean'] - monthly_stats['std']
    
    # Crear gráfico principal
    fig_series = go.Figure()
    
    # Banda de confianza
    fig_series.add_trace(go.Scatter(
        x=monthly_stats['date'], 
        y=monthly_stats['upper'],
        mode='lines', 
        line=dict(width=0), 
        showlegend=False, 
        hoverinfo='skip'
    ))
    
    fig_series.add_trace(go.Scatter(
        x=monthly_stats['date'], 
        y=monthly_stats['lower'],
        mode='lines', 
        line=dict(width=0), 
        fill='tonexty', 
        fillcolor='rgba(0,100,80,0.2)', 
        name='±1 Desv. Estándar',
        hoverinfo='skip'
    ))
    
    # Líneas principales
    fig_series.add_trace(go.Scatter(
        x=monthly_stats['date'], 
        y=monthly_stats['mean'],
        mode='lines+markers', 
        name='Precio Promedio',
        line=dict(color='#1f77b4', width=3),
        hovertemplate='<b>%{fullData.name}</b><br>Fecha: %{x}<br>Precio: $%{y:,.0f}<extra></extra>'
    ))
    
    fig_series.add_trace(go.Scatter(
        x=monthly_stats['date'], 
        y=monthly_stats['median'],
        mode='lines+markers', 
        name='Precio Mediano',
        line=dict(color='#ff7f0e', width=2, dash='dash'),
        hovertemplate='<b>%{fullData.name}</b><br>Fecha: %{x}<br>Precio: $%{y:,.0f}<extra></extra>'
    ))
    
    # Línea de volumen (ventas) en eje secundario
    fig_series.add_trace(go.Scatter(
        x=monthly_stats['date'], 
        y=monthly_stats['count'] * 1000,  # Escalar para visualización
        mode='lines', 
        name='Volumen Ventas (×1000)',
        line=dict(color='green', width=1, dash='dot'),
        yaxis='y2',
        hovertemplate='<b>Volumen de Ventas</b><br>Fecha: %{x}<br>Ventas: %{customdata}<extra></extra>',
        customdata=monthly_stats['count']
    ))
    
    fig_series.update_layout(
        title="Evolución Temporal de Precios y Volumen de Ventas",
        xaxis_title="Fecha", 
        yaxis_title="Precio ($)",
        yaxis2=dict(
            title="Número de Ventas",
            overlaying='y',
            side='right'
        ),
        hovermode='x unified',
        height=500
    )
    
    st.plotly_chart(fig_series, use_container_width=True)
    
    # Análisis por regiones
    st.subheader("🗺️ Análisis por Regiones de King County")
    
    # Preparar datos por región
    region_monthly = df.groupby(['year_month', 'region'])['price'].mean().unstack(fill_value=0)
    region_monthly.index = region_monthly.index.to_timestamp()
    
    # Gráfico de regiones
    fig_regions = go.Figure()
    colors = px.colors.qualitative.Set2
    
    for i, region in enumerate(region_monthly.columns):
        fig_regions.add_trace(go.Scatter(
            x=region_monthly.index, 
            y=region_monthly[region],
            mode='lines+markers', 
            name=region,
            line=dict(color=colors[i % len(colors)], width=2),
            hovertemplate=f'<b>{region}</b><br>Fecha: %{{x}}<br>Precio Promedio: $%{{y:,.0f}}<extra></extra>'
        ))
    
    fig_regions.update_layout(
        title="Tendencias de Precios por Región",
        xaxis_title="Fecha", 
        yaxis_title="Precio Promedio ($)",
        hovermode='x unified',
        height=450
    )
    st.plotly_chart(fig_regions, use_container_width=True)
    
    # Análisis estacional
    st.subheader("📅 Análisis Estacional")
    
    col_left, col_right = st.columns(2)
    
    with col_left:
        # Precios por mes
        monthly_avg = df.groupby('month')['price'].mean().reset_index()
        monthly_avg['month_name'] = monthly_avg['month'].map({
            1:'Ene', 2:'Feb', 3:'Mar', 4:'Abr', 5:'May', 6:'Jun',
            7:'Jul', 8:'Ago', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dic'
        })
        
        fig_seasonal = go.Figure()
        fig_seasonal.add_trace(go.Bar(
            x=monthly_avg['month_name'], 
            y=monthly_avg['price'],
            marker_color='lightblue',
            text=[f'${x:,.0f}' for x in monthly_avg['price']],
            textposition='outside'
        ))
        fig_seasonal.update_layout(
            title="Precio Promedio por Mes",
            xaxis_title="Mes",
            yaxis_title="Precio Promedio ($)",
            height=400
        )
        st.plotly_chart(fig_seasonal, use_container_width=True)
    
    with col_right:
        # Volumen por mes
        monthly_volume = df.groupby('month').size().reset_index(name='count')
        monthly_volume['month_name'] = monthly_volume['month'].map({
            1:'Ene', 2:'Feb', 3:'Mar', 4:'Abr', 5:'May', 6:'Jun',
            7:'Jul', 8:'Ago', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dic'
        })
        
        fig_volume = go.Figure()
        fig_volume.add_trace(go.Bar(
            x=monthly_volume['month_name'], 
            y=monthly_volume['count'],
            marker_color='lightgreen',
            text=monthly_volume['count'],
            textposition='outside'
        ))
        fig_volume.update_layout(
            title="Volumen de Ventas por Mes",
            xaxis_title="Mes",
            yaxis_title="Número de Ventas",
            height=400
        )
        st.plotly_chart(fig_volume, use_container_width=True)
    
    # Scatter plot interactivo multidimensional
    st.subheader("🎯 Análisis Multidimensional Interactivo")
    
    # Opciones de scatter plot
    scatter_options = {
        'bedrooms': 'Número de Habitaciones',
        'bathrooms': 'Número de Baños', 
        'waterfront': 'Frente al Agua',
        'grade': 'Calidad (Grade)',
        'condition': 'Condición',
        'region': 'Región',
        'price_category': 'Categoría de Precio',
        'size_category': 'Categoría de Tamaño'
    }
    
    size_options = {
        'sqft_living': 'Área Interior',
        'sqft_lot': 'Área del Lote', 
        'house_age': 'Edad de la Casa',
        'grade': 'Calidad'
    }
    
    col1, col2 = st.columns(2)
    with col1:
        color_by = st.selectbox(
            "Colorear por:", 
            list(scatter_options.keys()), 
            format_func=lambda x: scatter_options[x],
            index=2  # waterfront por defecto
        )
    
    with col2:
        size_by = st.selectbox(
            "Tamaño por:", 
            list(size_options.keys()),
            format_func=lambda x: size_options[x],
            index=0  # sqft_living por defecto
        )
    
    # Crear scatter plot
    sample_size = min(5000, len(df))  # Sample para performance
    df_sample = df.sample(n=sample_size, random_state=42)
    
    fig_scatter = px.scatter(
        df_sample,
        x='date', 
        y='price', 
        color=color_by,
        size=size_by,
        hover_data=['bedrooms', 'bathrooms', 'sqft_living', 'region'],
        title=f'Dispersión Temporal: Precios coloreados por {scatter_options[color_by]}',
        labels={'date': 'Fecha', 'price': 'Precio ($)'},
        opacity=0.7
    )
    
    fig_scatter.update_layout(
        height=600,
        showlegend=True
    )
    st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Información adicional del scatter plot
    st.info(f"📊 Mostrando {sample_size:,} propiedades de {len(df):,} totales para optimizar rendimiento")

if __name__ == "__main__":
    main()