import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.image as mpimg
import os
from pathlib import Path

# Configuración del directorio base
BASE_DIR = Path('house_analysis_artifacts')

def show_mlflow_analysis(df):
    """Módulo principal para mostrar análisis de MLflow y modelos"""
    
    st.header("🤖 MLflow & Análisis de Modelos")
    st.markdown("---")

    # Sidebar para navegación del módulo
    mlflow_section = st.selectbox(
        "Selecciona una sección:",
        ["📊 Resumen Ejecutivo", "🤖 Modelos", "📈 Métricas", "🔍 Predicciones", 
         "📊 Datos", "📊 Contribuciones Features", "🔮 Prophet"]
    )

    if mlflow_section == "📊 Resumen Ejecutivo":
        show_executive_summary()
    elif mlflow_section == "🤖 Modelos":
        show_models_info()
    elif mlflow_section == "📈 Métricas":
        show_metrics_analysis(df)
    elif mlflow_section == "🔍 Predicciones":
        show_predictions_interface(df)
    elif mlflow_section == "📊 Datos":
        show_data_exploration(df)
    elif mlflow_section == "📊 Contribuciones Features":
        show_feature_contributions()
    elif mlflow_section == "🔮 Prophet":
        show_prophet_analysis()

# Funciones de utilidad
@st.cache_data
def load_json_data(filename):
    """Cargar datos JSON desde la carpeta de artifacts"""
    try:
        file_path = BASE_DIR / filename
        if file_path.exists():
            with open(file_path, 'r') as f:
                return json.load(f)
        return None
    except Exception as e:
        st.error(f"Error cargando {filename}: {e}")
        return None

@st.cache_data
def load_csv_data(filename):
    """Cargar datos CSV desde la carpeta de artifacts"""
    try:
        file_path = BASE_DIR / filename
        if file_path.exists():
            return pd.read_csv(file_path)
        return None
    except Exception as e:
        st.error(f"Error cargando {filename}: {e}")
        return None

@st.cache_resource
def load_pickle_model(filename):
    """Cargar modelo pickle desde la carpeta de artifacts"""
    try:
        file_path = BASE_DIR / filename
        if file_path.exists():
            with open(file_path, 'rb') as f:
                return pickle.load(f)
        return None
    except Exception as e:
        st.error(f"Error cargando modelo {filename}: {e}")
        return None

def create_time_series_plot(data, title="Serie Temporal"):
    """Crear gráfico de serie temporal con matplotlib"""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(data['ds'], data['y'], linewidth=2, color='steelblue')
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('Fecha', fontsize=12)
    ax.set_ylabel('Precio', fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig

def create_feature_contributions_plot(contributions_data, model_name):
    """Crear gráfico de contribuciones de features"""
    positive_features = pd.DataFrame(contributions_data.get('positive_features', []))
    negative_features = pd.DataFrame(contributions_data.get('negative_features', []))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    # Features positivos
    if not positive_features.empty:
        top_positive = positive_features.head(10).sort_values('importance')
        ax1.barh(range(len(top_positive)), top_positive['importance'], color='green', alpha=0.7)
        ax1.set_yticks(range(len(top_positive)))
        ax1.set_yticklabels(top_positive['feature'])
        ax1.set_title(f'Top 10 Features Positivos - {model_name}', fontweight='bold')
        ax1.set_xlabel('Importancia')
        ax1.grid(True, alpha=0.3)
    else:
        ax1.text(0.5, 0.5, 'No hay features positivos', 
                ha='center', va='center', transform=ax1.transAxes, fontsize=14)
        ax1.set_title(f'Features Positivos - {model_name}', fontweight='bold')

    # Features negativos
    if not negative_features.empty:
        top_negative = negative_features.head(10).sort_values('importance', ascending=False)
        ax2.barh(range(len(top_negative)), top_negative['importance'], color='red', alpha=0.7)
        ax2.set_yticks(range(len(top_negative)))
        ax2.set_yticklabels(top_negative['feature'])
        ax2.set_title(f'Top 10 Features Negativos - {model_name}', fontweight='bold')
        ax2.set_xlabel('Importancia')
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, 'No hay features negativos', 
                ha='center', va='center', transform=ax2.transAxes, fontsize=14)
        ax2.set_title(f'Features Negativos - {model_name}', fontweight='bold')

    plt.tight_layout()
    return fig

# Secciones principales
def show_executive_summary():
    """Mostrar resumen ejecutivo de los modelos"""
    st.subheader("📊 Resumen Ejecutivo")

    # Cargar métricas principales
    rf_opt = load_json_data('metrics_random_forest_optimizado.json')
    xgb_opt = load_json_data('metrics_xgboost_optimizado.json')
    rf_base = load_json_data('metrics_random_forest_baseline.json')
    xgb_base = load_json_data('metrics_xgboost_baseline.json')

    if all([rf_opt, xgb_opt, rf_base, xgb_base]):
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("🌲 RF Optimizado RMSE", f"${rf_opt['test_rmse']:,.0f}")
            st.metric("Overfitting Ratio", f"{rf_opt['overfitting_ratio']:.3f}")

        with col2:
            st.metric("🚀 XGB Optimizado RMSE", f"${xgb_opt['test_rmse']:,.0f}")
            st.metric("Overfitting Ratio", f"{xgb_opt['overfitting_ratio']:.3f}")

        with col3:
            st.metric("🌲 RF Baseline RMSE", f"${rf_base['test_rmse']:,.0f}")
            st.metric("Overfitting Ratio", f"{rf_base['overfitting_ratio']:.3f}")

        with col4:
            st.metric("🚀 XGB Baseline RMSE", f"${xgb_base['test_rmse']:,.0f}")
            st.metric("Overfitting Ratio", f"{xgb_base['overfitting_ratio']:.3f}")

        # Gráfico comparativo
        st.subheader("📈 Comparación de Rendimiento")

        models = ['RF Baseline', 'RF Optimizado', 'XGB Baseline', 'XGB Optimizado']
        test_rmse = [rf_base['test_rmse'], rf_opt['test_rmse'], 
                    xgb_base['test_rmse'], xgb_opt['test_rmse']]
        overfitting_ratios = [rf_base['overfitting_ratio'], rf_opt['overfitting_ratio'],
                            xgb_base['overfitting_ratio'], xgb_opt['overfitting_ratio']]

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=['Test RMSE', 'Overfitting Ratio'],
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )

        fig.add_trace(
            go.Bar(x=models, y=test_rmse, name="Test RMSE", marker_color='lightblue'),
            row=1, col=1
        )

        fig.add_trace(
            go.Bar(x=models, y=overfitting_ratios, name="Overfitting Ratio", marker_color='lightcoral'),
            row=1, col=2
        )

        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ No se encontraron todos los archivos de métricas necesarios")

def show_models_info():
    """Mostrar información de modelos"""
    st.subheader("🤖 Información de Modelos")

    tab1, tab2, tab3 = st.tabs(["🌲 Random Forest", "🚀 XGBoost", "🔮 Prophet"])

    with tab1:
        st.subheader("🌲 Random Forest")
        rf_info = load_json_data('rf_best_model_info.json')
        if rf_info:
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Mejores Parámetros:**")
                for param, value in rf_info['best_params'].items():
                    st.write(f"- {param}: {value}")
            with col2:
                st.write("**Información del Entrenamiento:**")
                st.write(f"- Combinaciones probadas: {rf_info.get('total_combinations_tested', 'N/A')}")
                st.write(f"- Total fits: {rf_info.get('total_fits', 'N/A')}")
                st.write(f"- Mejor CV Score: ${rf_info.get('best_score', 0):,.0f}")
        else:
            st.info("No se encontró información del modelo Random Forest")

    with tab2:
        st.subheader("🚀 XGBoost")
        xgb_info = load_json_data('xgb_best_model_info.json')
        if xgb_info:
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Mejores Parámetros:**")
                for param, value in xgb_info['best_params'].items():
                    st.write(f"- {param}: {value}")
            with col2:
                st.write("**Información del Entrenamiento:**")
                st.write(f"- Combinaciones probadas: {xgb_info.get('total_combinations_tested', 'N/A')}")
                st.write(f"- Total fits: {xgb_info.get('total_fits', 'N/A')}")
                st.write(f"- Mejor CV Score: ${xgb_info.get('best_score', 0):,.0f}")
        else:
            st.info("No se encontró información del modelo XGBoost")

    with tab3:
        st.subheader("🔮 Prophet")
        prophet_metrics = load_json_data('prophet_metrics.json')
        if prophet_metrics:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("RMSE", f"${prophet_metrics['rmse']:,.0f}")
                st.metric("MAPE", f"{prophet_metrics['mape']:.2f}%")
            with col2:
                st.write(f"**Datos de entrenamiento:** {prophet_metrics.get('train_size', 'N/A')}")
                st.write(f"**Datos de testing:** {prophet_metrics.get('test_size', 'N/A')}")
        else:
            st.info("No se encontraron métricas de Prophet")

def show_metrics_analysis(df):
    """Mostrar análisis de métricas"""
    st.subheader("📈 Análisis de Métricas")

    # Feature Importance
    st.subheader("🎯 Importancia de Features")
    feature_imp = load_csv_data('feature_importance_comparison.csv')
    if feature_imp is not None:
        fig = px.bar(
            feature_imp.head(10).sort_values('avg_importance'),
            x='avg_importance',
            y='feature',
            orientation='h',
            title='Top 10 Features más importantes',
            color='avg_importance',
            color_continuous_scale='viridis'
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("📋 Tabla de Importancia de Features")
        st.dataframe(feature_imp.head(15), use_container_width=True)
    else:
        st.warning("⚠️ No se encontró el archivo de importancia de features")

def show_predictions_interface(df):
    """Interfaz para realizar predicciones"""
    st.subheader("🔍 Realizar Predicciones")

    # Cargar modelo
    model_choice = st.selectbox("Selecciona modelo:", ["Random Forest Optimizado", "XGBoost Optimizado"])

    if model_choice == "Random Forest Optimizado":
        model = load_pickle_model('random_forest_optimized.pkl')
    else:
        model = load_pickle_model('xgboost_optimized.pkl')

    if model:
        st.subheader("🏠 Ingresa las características de la vivienda:")

        col1, col2, col3 = st.columns(3)

        with col1:
            bedrooms = st.number_input("Dormitorios", min_value=1, max_value=10, value=3)
            bathrooms = st.number_input("Baños", min_value=1.0, max_value=8.0, value=2.0, step=0.5)
            sqft_living = st.number_input("Pies² habitables", min_value=500, max_value=10000, value=2000)
            sqft_lot = st.number_input("Pies² del lote", min_value=500, max_value=50000, value=7000)
            floors = st.number_input("Pisos", min_value=1.0, max_value=3.5, value=1.0, step=0.5)
            waterfront = st.selectbox("Vista al agua", [0, 1])

        with col2:
            view = st.number_input("Vista (0-4)", min_value=0, max_value=4, value=0)
            condition = st.number_input("Condición (1-5)", min_value=1, max_value=5, value=3)
            grade = st.number_input("Grado (1-13)", min_value=1, max_value=13, value=7)
            sqft_above = st.number_input("Pies² sobre suelo", min_value=500, max_value=8000, value=1500)
            sqft_basement = st.number_input("Pies² sótano", min_value=0, max_value=4000, value=0)

        with col3:
            age = st.number_input("Edad de la casa", min_value=0, max_value=120, value=20)
            renovated = st.selectbox("Renovada", [0, 1])
            year = st.number_input("Año", min_value=2014, max_value=2015, value=2014)
            month = st.number_input("Mes", min_value=1, max_value=12, value=6)
            sqft_living15 = st.number_input("Pies² habitables (15 vecinos)", min_value=500, max_value=6000, value=2000)
            sqft_lot15 = st.number_input("Pies² lote (15 vecinos)", min_value=500, max_value=30000, value=7000)

        if st.button("🔮 Predecir Precio"):
            try:
                features = np.array([[bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront,
                                    view, condition, grade, sqft_above, sqft_basement, age, renovated,
                                    year, month, sqft_living15, sqft_lot15]])

                prediction = model.predict(features)[0]
                st.success(f"💰 Precio predicho: ${prediction:,.0f}")
                
                # Mostrar estadísticas contextuales
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.info(f"📊 Precio promedio del dataset: ${df['price'].mean():,.0f}")
                with col_b:
                    percentile = (df['price'] < prediction).mean() * 100
                    st.info(f"📈 Percentil: {percentile:.1f}%")
                with col_c:
                    if prediction > df['price'].mean():
                        st.info("🔥 Por encima del promedio")
                    else:
                        st.info("💡 Por debajo del promedio")
                        
            except Exception as e:
                st.error(f"Error en la predicción: {e}")
    else:
        st.warning(f"⚠️ No se pudo cargar el modelo {model_choice}")

def show_data_exploration(df):
    """Mostrar exploración de datos"""
    st.subheader("📊 Exploración de Datos")

    # Cargar datos
    data_original = load_csv_data('dataset_original.csv')
    data_cleaned = load_csv_data('dataset_cleaned.csv')

    if data_original is not None and data_cleaned is not None:
        tab1, tab2 = st.tabs(["📋 Información General", "📈 Distribuciones"])

        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Dataset Original")
                st.write(f"Filas: {len(data_original):,}")
                st.write(f"Columnas: {len(data_original.columns)}")
            with col2:
                st.subheader("Dataset Limpio")
                st.write(f"Filas: {len(data_cleaned):,}")
                st.write(f"Columnas: {len(data_cleaned.columns)}")

            st.subheader("Primeras 10 filas del dataset limpio:")
            st.dataframe(data_cleaned.head(10), use_container_width=True)

        with tab2:
            st.subheader("📈 Distribución de Precios")

            fig = px.histogram(
                data_cleaned, 
                x='price', 
                nbins=50,
                title='Distribución de Precios de Vivienda',
                color_discrete_sequence=['lightblue']
            )
            st.plotly_chart(fig, use_container_width=True)

            # Correlaciones
            st.subheader("🔗 Matriz de Correlaciones")
            numeric_cols = data_cleaned.select_dtypes(include=[np.number]).columns
            corr_matrix = data_cleaned[numeric_cols].corr()

            fig = px.imshow(
                corr_matrix,
                title='Matriz de Correlaciones',
                aspect='auto',
                color_continuous_scale='RdBu_r'
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ No se encontraron los datasets originales y limpios")
        
        # Usar el dataset actual como alternativa
        st.subheader("📈 Distribución de Precios (Dataset Actual)")
        fig = px.histogram(
            df, 
            x='price', 
            nbins=50,
            title='Distribución de Precios de Vivienda',
            color_discrete_sequence=['lightblue']
        )
        st.plotly_chart(fig, use_container_width=True)

def show_feature_contributions():
    """Mostrar contribuciones de features"""
    st.subheader("📊 Contribuciones de Features")

    tab1, tab2 = st.tabs(["🌲 Random Forest", "🚀 XGBoost"])

    with tab1:
        st.subheader("🌲 Random Forest - Contribuciones de Features")
        rf_contrib = load_json_data('feature_contributions_random_forest.json')

        if rf_contrib:
            col1, col2 = st.columns(2)

            with col1:
                st.metric("Features que aportan positivamente", f"{rf_contrib.get('positive_features_count', 0)}")
                st.metric("Porcentaje de features positivos", f"{rf_contrib.get('positive_percentage', 0):.1f}%")
                st.metric("Importancia positiva total", f"{rf_contrib.get('positive_importance_total', 0):.4f}")

            with col2:
                st.metric("Features que aportan negativamente", f"{rf_contrib.get('negative_features_count', 0)}")
                st.metric("Porcentaje de features negativos", f"{rf_contrib.get('negative_percentage', 0):.1f}%")
                st.metric("Importancia negativa total", f"{rf_contrib.get('negative_importance_total', 0):.4f}")

            # Crear y mostrar gráfico con matplotlib
            fig = create_feature_contributions_plot(rf_contrib, "Random Forest")
            st.pyplot(fig)

            # Mostrar features positivos y negativos
            col3, col4 = st.columns(2)

            with col3:
                st.subheader("✅ Features que aportan positivamente")
                positive_df = pd.DataFrame(rf_contrib.get('positive_features', []))
                if not positive_df.empty:
                    st.dataframe(positive_df.sort_values('importance', ascending=False), use_container_width=True)
                else:
                    st.info("No hay features con contribución positiva")

            with col4:
                st.subheader("❌ Features que aportan negativamente")
                negative_df = pd.DataFrame(rf_contrib.get('negative_features', []))
                if not negative_df.empty:
                    st.dataframe(negative_df.sort_values('importance', ascending=True), use_container_width=True)
                else:
                    st.info("No hay features con contribución negativa")
        else:
            st.warning("⚠️ No se encontraron datos de contribuciones de Random Forest")

    with tab2:
        st.subheader("🚀 XGBoost - Contribuciones de Features")
        xgb_contrib = load_json_data('feature_contributions_xgboost.json')

        if xgb_contrib:
            col1, col2 = st.columns(2)

            with col1:
                st.metric("Features que aportan positivamente", f"{xgb_contrib.get('positive_features_count', 0)}")
                st.metric("Porcentaje de features positivos", f"{xgb_contrib.get('positive_percentage', 0):.1f}%")
                st.metric("Importancia positiva total", f"{xgb_contrib.get('positive_importance_total', 0):.4f}")

            with col2:
                st.metric("Features que aportan negativamente", f"{xgb_contrib.get('negative_features_count', 0)}")
                st.metric("Porcentaje de features negativos", f"{xgb_contrib.get('negative_percentage', 0):.1f}%")
                st.metric("Importancia negativa total", f"{xgb_contrib.get('negative_importance_total', 0):.4f}")

            # Crear y mostrar gráfico con matplotlib
            fig = create_feature_contributions_plot(xgb_contrib, "XGBoost")
            st.pyplot(fig)

            # Mostrar features positivos y negativos
            col3, col4 = st.columns(2)

            with col3:
                st.subheader("✅ Features que aportan positivamente")
                positive_df = pd.DataFrame(xgb_contrib.get('positive_features', []))
                if not positive_df.empty:
                    st.dataframe(positive_df.sort_values('importance', ascending=False), use_container_width=True)
                else:
                    st.info("No hay features con contribución positiva")

            with col4:
                st.subheader("❌ Features que aportan negativamente")
                negative_df = pd.DataFrame(xgb_contrib.get('negative_features', []))
                if not negative_df.empty:
                    st.dataframe(negative_df.sort_values('importance', ascending=True), use_container_width=True)
                else:
                    st.info("No hay features con contribución negativa")
        else:
            st.warning("⚠️ No se encontraron datos de contribuciones de XGBoost")

def show_prophet_analysis():
    """Mostrar análisis temporal con Prophet"""
    st.subheader("🔮 Análisis Temporal con Prophet")

    prophet_metrics = load_json_data('prophet_metrics.json')

    if prophet_metrics:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("RMSE", f"${prophet_metrics['rmse']:,.0f}")
        with col2:
            st.metric("MAPE", f"{prophet_metrics['mape']:.2f}%")

    # Cargar y mostrar datos de Prophet con matplotlib
    prophet_data = load_csv_data('prophet_data.csv')
    if prophet_data is not None:
        # Convertir columna de fecha
        prophet_data['ds'] = pd.to_datetime(prophet_data['ds'])

        st.subheader("📊 Evolución Temporal de Precios")

        # Crear gráfico con matplotlib
        fig = create_time_series_plot(prophet_data, "Evolución Temporal de Precios de Vivienda")
        st.pyplot(fig)

        # Estadísticas básicas
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Precio Promedio", f"${prophet_data['y'].mean():,.0f}")
        with col2:
            st.metric("Precio Máximo", f"${prophet_data['y'].max():,.0f}")
        with col3:
            st.metric("Precio Mínimo", f"${prophet_data['y'].min():,.0f}")

        # Mostrar datos tabulares
        st.subheader("📋 Datos de Prophet")
        st.dataframe(prophet_data.head(10), use_container_width=True)
    else:
        st.warning("⚠️ No se encontraron datos de Prophet")

    # Intentar mostrar gráficas guardadas de Prophet
    st.subheader("📈 Visualizaciones de Prophet")
    col1, col2 = st.columns(2)

    with col1:
        try:
            img_path = BASE_DIR / 'prophet_forecast.png'
            if img_path.exists():
                img = mpimg.imread(img_path)
                st.image(img, caption='Forecast de Prophet', use_container_width=True)
            else:
                st.info("📊 Imagen de forecast no disponible")
        except Exception as e:
            st.warning(f"No se pudo cargar la imagen de forecast: {e}")

    with col2:
        try:
            img_path = BASE_DIR / 'prophet_components.png'
            if img_path.exists():
                img = mpimg.imread(img_path)
                st.image(img, caption='Componentes de Prophet', use_container_width=True)
            else:
                st.info("📊 Imagen de componentes no disponible")
        except Exception as e:
            st.warning(f"No se pudo cargar la imagen de componentes: {e}")

def check_available_files():
    """Verificar archivos disponibles en la carpeta de artifacts"""
    if not BASE_DIR.exists():
        st.error(f"❌ La carpeta {BASE_DIR} no existe")
        return []
    
    files = list(BASE_DIR.glob('*'))
    return [f.name for f in files if f.is_file()]