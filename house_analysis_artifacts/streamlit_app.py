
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

# Configuración de página
st.set_page_config(
    page_title="Análisis de Precios de Vivienda",
    page_icon="🏠",
    layout="wide"
)

# Función para cargar datos
@st.cache_data
def load_data(filename):
    try:
        if filename.endswith('.csv'):
            return pd.read_csv(filename)
        elif filename.endswith('.json'):
            with open(filename, 'r') as f:
                return json.load(f)
    except:
        return None

@st.cache_resource
def load_model(filename):
    try:
        with open(filename, 'rb') as f:
            return pickle.load(f)
    except:
        return None

# Función para crear gráficos con matplotlib
def create_time_series_plot(data, title="Serie Temporal"):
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
    positive_features = pd.DataFrame(contributions_data['positive_features'])
    negative_features = pd.DataFrame(contributions_data['negative_features'])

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

# Título principal
st.title("🏠 Análisis Completo de Precios de Vivienda")
st.markdown("---")

# Sidebar para navegación
st.sidebar.title("📋 Navegación")
section = st.sidebar.selectbox(
    "Selecciona una sección:",
    ["📊 Resumen Ejecutivo", "🤖 Modelos", "📈 Métricas", "🔍 Predicciones", "📊 Datos", "📊 Contribuciones Features", "🔮 Prophet"]
)

if section == "📊 Resumen Ejecutivo":
    st.header("📊 Resumen Ejecutivo")

    # Cargar métricas principales
    rf_opt = load_data('metrics_random_forest_optimizado.json')
    xgb_opt = load_data('metrics_xgboost_optimizado.json')
    rf_base = load_data('metrics_random_forest_baseline.json')
    xgb_base = load_data('metrics_xgboost_baseline.json')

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
            go.Bar(x=models, y=test_rmse, name="Test RMSE"),
            row=1, col=1
        )

        fig.add_trace(
            go.Bar(x=models, y=overfitting_ratios, name="Overfitting Ratio"),
            row=1, col=2
        )

        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

elif section == "🤖 Modelos":
    st.header("🤖 Información de Modelos")

    tab1, tab2, tab3 = st.tabs(["🌲 Random Forest", "🚀 XGBoost", "🔮 Prophet"])

    with tab1:
        st.subheader("🌲 Random Forest")
        rf_info = load_data('rf_best_model_info.json')
        if rf_info:
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Mejores Parámetros:**")
                for param, value in rf_info['best_params'].items():
                    st.write(f"- {param}: {value}")
            with col2:
                st.write("**Información del Entrenamiento:**")
                st.write(f"- Combinaciones probadas: {rf_info['total_combinations_tested']}")
                st.write(f"- Total fits: {rf_info['total_fits']}")
                st.write(f"- Mejor CV Score: ${rf_info['best_score']:,.0f}")

    with tab2:
        st.subheader("🚀 XGBoost")
        xgb_info = load_data('xgb_best_model_info.json')
        if xgb_info:
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Mejores Parámetros:**")
                for param, value in xgb_info['best_params'].items():
                    st.write(f"- {param}: {value}")
            with col2:
                st.write("**Información del Entrenamiento:**")
                st.write(f"- Combinaciones probadas: {xgb_info['total_combinations_tested']}")
                st.write(f"- Total fits: {xgb_info['total_fits']}")
                st.write(f"- Mejor CV Score: ${xgb_info['best_score']:,.0f}")

    with tab3:
        st.subheader("🔮 Prophet")
        prophet_metrics = load_data('prophet_metrics.json')
        if prophet_metrics:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("RMSE", f"${prophet_metrics['rmse']:,.0f}")
                st.metric("MAPE", f"{prophet_metrics['mape']:.2f}%")
            with col2:
                st.write(f"**Datos de entrenamiento:** {prophet_metrics['train_size']}")
                st.write(f"**Datos de testing:** {prophet_metrics['test_size']}")

elif section == "📈 Métricas":
    st.header("📈 Análisis de Métricas")

    # Feature Importance
    st.subheader("🎯 Importancia de Features")
    feature_imp = load_data('feature_importance_comparison.csv')
    if feature_imp is not None:
        fig = px.bar(
            feature_imp.head(10).sort_values('avg_importance'),
            x='avg_importance',
            y='feature',
            orientation='h',
            title='Top 10 Features más importantes'
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(feature_imp.head(15))

elif section == "📊 Contribuciones Features":
    st.header("📊 Contribuciones de Features")

    tab1, tab2 = st.tabs(["🌲 Random Forest", "🚀 XGBoost"])

    with tab1:
        st.subheader("🌲 Random Forest - Contribuciones de Features")
        rf_contrib = load_data('feature_contributions_random_forest.json')

        if rf_contrib:
            col1, col2 = st.columns(2)

            with col1:
                st.metric("Features que aportan positivamente", f"{rf_contrib['positive_features_count']}")
                st.metric("Porcentaje de features positivos", f"{rf_contrib['positive_percentage']:.1f}%")
                st.metric("Importancia positiva total", f"{rf_contrib['positive_importance_total']:.4f}")

            with col2:
                st.metric("Features que aportan negativamente", f"{rf_contrib['negative_features_count']}")
                st.metric("Porcentaje de features negativos", f"{rf_contrib['negative_percentage']:.1f}%")
                st.metric("Importancia negativa total", f"{rf_contrib['negative_importance_total']:.4f}")

            # Crear y mostrar gráfico con matplotlib
            fig = create_feature_contributions_plot(rf_contrib, "Random Forest")
            st.pyplot(fig)

            # Mostrar features positivos y negativos
            col3, col4 = st.columns(2)

            with col3:
                st.subheader("✅ Features que aportan positivamente")
                positive_df = pd.DataFrame(rf_contrib['positive_features'])
                if not positive_df.empty:
                    st.dataframe(positive_df.sort_values('importance', ascending=False))

            with col4:
                st.subheader("❌ Features que aportan negativamente")
                negative_df = pd.DataFrame(rf_contrib['negative_features'])
                if not negative_df.empty:
                    st.dataframe(negative_df.sort_values('importance', ascending=True))
                else:
                    st.info("No hay features con contribución negativa")

    with tab2:
        st.subheader("🚀 XGBoost - Contribuciones de Features")
        xgb_contrib = load_data('feature_contributions_xgboost.json')

        if xgb_contrib:
            col1, col2 = st.columns(2)

            with col1:
                st.metric("Features que aportan positivamente", f"{xgb_contrib['positive_features_count']}")
                st.metric("Porcentaje de features positivos", f"{xgb_contrib['positive_percentage']:.1f}%")
                st.metric("Importancia positiva total", f"{xgb_contrib['positive_importance_total']:.4f}")

            with col2:
                st.metric("Features que aportan negativamente", f"{xgb_contrib['negative_features_count']}")
                st.metric("Porcentaje de features negativos", f"{xgb_contrib['negative_percentage']:.1f}%")
                st.metric("Importancia negativa total", f"{xgb_contrib['negative_importance_total']:.4f}")

            # Crear y mostrar gráfico con matplotlib
            fig = create_feature_contributions_plot(xgb_contrib, "XGBoost")
            st.pyplot(fig)

            # Mostrar features positivos y negativos
            col3, col4 = st.columns(2)

            with col3:
                st.subheader("✅ Features que aportan positivamente")
                positive_df = pd.DataFrame(xgb_contrib['positive_features'])
                if not positive_df.empty:
                    st.dataframe(positive_df.sort_values('importance', ascending=False))

            with col4:
                st.subheader("❌ Features que aportan negativamente")
                negative_df = pd.DataFrame(xgb_contrib['negative_features'])
                if not negative_df.empty:
                    st.dataframe(negative_df.sort_values('importance', ascending=True))
                else:
                    st.info("No hay features con contribución negativa")

elif section == "🔮 Prophet":
    st.header("🔮 Análisis Temporal con Prophet")

    prophet_metrics = load_data('prophet_metrics.json')

    if prophet_metrics:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("RMSE", f"${prophet_metrics['rmse']:,.0f}")
        with col2:
            st.metric("MAPE", f"{prophet_metrics['mape']:.2f}%")

    # Cargar y mostrar datos de Prophet con matplotlib
    prophet_data = load_data('prophet_data.csv')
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

    # Intentar mostrar gráficas guardadas de Prophet
    col1, col2 = st.columns(2)

    with col1:
        try:
            img = mpimg.imread('prophet_forecast.png')
            st.image(img, caption='Forecast de Prophet', use_container_width=True)
        except:
            st.warning("No se pudo cargar la imagen de forecast de Prophet")

    with col2:
        try:
            img = mpimg.imread('prophet_components.png')
            st.image(img, caption='Componentes de Prophet', use_container_width=True)
        except:
            st.warning("No se pudo cargar la imagen de componentes de Prophet")

elif section == "🔍 Predicciones":
    st.header("🔍 Realizar Predicciones")

    # Cargar modelo
    model_choice = st.selectbox("Selecciona modelo:", ["Random Forest Optimizado", "XGBoost Optimizado"])

    if model_choice == "Random Forest Optimizado":
        model = load_model('random_forest_optimized.pkl')
    else:
        model = load_model('xgboost_optimized.pkl')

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
            features = np.array([[bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront,
                                view, condition, grade, sqft_above, sqft_basement, age, renovated,
                                year, month, sqft_living15, sqft_lot15]])

            prediction = model.predict(features)[0]
            st.success(f"💰 Precio predicho: ${prediction:,.0f}")

elif section == "📊 Datos":
    st.header("📊 Exploración de Datos")

    # Cargar datos
    data_original = load_data('dataset_original.csv')
    data_cleaned = load_data('dataset_cleaned.csv')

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
            st.dataframe(data_cleaned.head(10))

        with tab2:
            st.subheader("📈 Distribución de Precios")

            fig = px.histogram(
                data_cleaned, 
                x='price', 
                nbins=50,
                title='Distribución de Precios de Vivienda'
            )
            st.plotly_chart(fig, use_container_width=True)

            # Correlaciones
            st.subheader("🔗 Matriz de Correlaciones")
            numeric_cols = data_cleaned.select_dtypes(include=[np.number]).columns
            corr_matrix = data_cleaned[numeric_cols].corr()

            fig = px.imshow(
                corr_matrix,
                title='Matriz de Correlaciones',
                aspect='auto'
            )
            st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("🏠 **Análisis de Precios de Vivienda** - Optimización con GridSearch y Prophet")
