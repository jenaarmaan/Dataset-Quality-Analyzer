import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from analyzer import DatasetAnalyzer
import io

# Page Config
st.set_page_config(
    page_title="Dataset Quality Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load CSS
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Helper for loading data
@st.cache_data
def load_data(uploaded_file):
    if uploaded_file.name.endswith('.csv'):
        return pd.read_csv(uploaded_file)
    elif uploaded_file.name.endswith('.json'):
        return pd.read_json(uploaded_file)
    elif uploaded_file.name.endswith('.xlsx'):
        return pd.read_excel(uploaded_file)
    return None

def main():
    # Header
    st.markdown('<div class="main-header">Dataset Quality Analyzer</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Detect anomalies, identify duplicates, and score your AI training data hygiene.</div>', unsafe_allow_html=True)

    # Sidebar
    st.sidebar.title("🛠 Settings")
    uploaded_file = st.sidebar.file_uploader("Upload Dataset (CSV, JSON, XLSX)", type=["csv", "json", "xlsx"])
    
    anomaly_threshold = st.sidebar.slider("Anomaly Detection Sensitivity", 0.01, 0.20, 0.05)
    
    if uploaded_file is not None:
        df = load_data(uploaded_file)
        if df is not None:
            analyzer = DatasetAnalyzer(df)
            
            # --- OVERVIEW SECTION ---
            st.markdown("### 📈 Dataset Overview")
            stats = analyzer.get_basic_stats()
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Samples", stats["total_rows"])
            with col2:
                st.metric("Features", stats["total_cols"])
            with col3:
                st.metric("Duplicate Rows", stats["duplicate_rows"])
            with col4:
                st.metric("Missing Values", stats["missing_values"])
            
            # --- QUALITY SCORE ---
            st.markdown("---")
            q_stats = analyzer.calculate_quality_score()
            
            c1, c2 = st.columns([1, 2])
            with c1:
                st.markdown("### 🏆 Quality Score")
                score = q_stats["score"]
                
                # Gauge Chart
                fig_gauge = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = score,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Overall Health"},
                    gauge = {
                        'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                        'bar': {'color': "#6366f1"},
                        'bgcolor': "rgba(0,0,0,0)",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 50], 'color': 'rgba(239, 68, 68, 0.2)'},
                            {'range': [50, 80], 'color': 'rgba(234, 179, 8, 0.2)'},
                            {'range': [80, 100], 'color': 'rgba(34, 197, 94, 0.2)'}],
                    }
                ))
                fig_gauge.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color': "white", 'family': "Outfit"})
                st.plotly_chart(fig_gauge, use_container_width=True)

            with c2:
                st.markdown("### 🧬 Score Breakdown")
                breakdown = q_stats["breakdown"]
                for key, val in breakdown.items():
                    st.write(f"**{key}**")
                    st.progress(val / 100)
                    st.caption(f"{val}%")

            # --- ANOMALY DETECTION ---
            st.markdown("---")
            st.markdown("### 🚨 Anomaly & Outlier Detection")
            
            anomalies, count = analyzer.detect_anomalies(contamination=anomaly_threshold)
            df['is_anomaly'] = anomalies
            
            col_a, col_b = st.columns([1, 1])
            with col_a:
                st.warning(f"Detected **{count}** potential anomalies using Isolation Forest.")
                if st.button("Download Clean Data"):
                    clean_df = df[df['is_anomaly'] == 0].drop(columns=['is_anomaly'])
                    csv = clean_df.to_csv(index=False)
                    st.download_button(label="Click to Download", data=csv, file_name="cleaned_dataset.csv", mime="text/csv")
            
            with col_b:
                if len(analyzer.numeric_cols) >= 2:
                    feat_x = st.selectbox("X-Axis Feature", analyzer.numeric_cols, index=0)
                    feat_y = st.selectbox("Y-Axis Feature", analyzer.numeric_cols, index=1 if len(analyzer.numeric_cols) > 1 else 0)
                    
                    fig_scatter = px.scatter(
                        df, x=feat_x, y=feat_y, 
                        color='is_anomaly', 
                        color_discrete_map={0: '#6366f1', 1: '#ef4444'},
                        title="Outlier Visualization",
                        template="plotly_dark"
                    )
                    st.plotly_chart(fig_scatter, use_container_width=True)
                else:
                    st.info("Upload a dataset with at least 2 numeric features for outlier visualization.")

            # --- MISSING VALUES ---
            st.markdown("---")
            st.markdown("### 🔍 Missing Data Analysis")
            missing_sum = analyzer.get_missing_summary()
            
            if not missing_sum.empty:
                cc1, cc2 = st.columns([1, 1])
                with cc1:
                    st.dataframe(missing_sum, use_container_width=True)
                with cc2:
                    fig_missing = px.bar(
                        missing_sum, x='Column', y='Percentage',
                        title="Missing Values % per Column",
                        color_discrete_sequence=['#a855f7'],
                        template="plotly_dark"
                    )
                    st.plotly_chart(fig_missing, use_container_width=True)
            else:
                st.success("No missing values detected! Perfect dataset coverage. ✨")

            # --- DATA PREVIEW ---
            st.markdown("---")
            st.markdown("### 📄 Data Preview (First 50 Rows)")
            st.dataframe(df.head(50), use_container_width=True)

        else:
            st.error("Could not parse file. Please upload a valid CSV, JSON, or XLSX.")
    else:
        # Initial Landing State
        st.info("👋 Welcome! Please upload a dataset in the sidebar to start the quality analysis.")
        
        # Add a demo dataset button
        if st.button("Load Sample Dataset"):
            # Create a messy sample dataset
            sample_data = {
                'Age': [25, 30, 35, 40, 200, 28, 32, 25], # 200 is an outlier
                'Salary': [50000, 60000, 70000, 80000, 55000, 62000, None, 50000], # one missing, one duplicate
                'Experience': [2, 5, 8, 12, 1, 4, 6, 2],
                'City': ['NY', 'SF', 'LA', 'CHI', 'NY', 'SF', 'LA', 'NY']
            }
            demo_df = pd.DataFrame(sample_data)
            # Re-run logic with demo_df would require a strategy, let's just show it
            st.write("Sample Data Preview (Messy Data):")
            st.table(demo_df)
            st.caption("This demo data contains one outlier (Age=200), one missing value (Salary), and one duplicate row.")

if __name__ == "__main__":
    main()
