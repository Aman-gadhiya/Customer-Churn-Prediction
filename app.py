# =============================================================================
# Customer Churn Prediction - Streamlit Web Application
# =============================================================================

# Import required libraries
import streamlit as st  # For building the web interface
import pandas as pd  # For data manipulation
import numpy as np  # For numerical operations
import joblib  # For loading saved models
import plotly.graph_objects as go  # For advanced visualizations
from datetime import datetime  # For timestamp in predictions

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================

# Set page configuration - must be the first Streamlit command
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CUSTOM CSS FOR BETTER VISIBILITY AND ELEGANT DESIGN
# =============================================================================

st.markdown("""
<style>
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Main container styling */
    .main {
        padding: 0rem 1.5rem;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #f0f2f6;
    }
    
    /* Card styling for better visual hierarchy */
    .st-emotion-cache-1r6slb0 {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        border: 1px solid #e9ecef;
    }
    
    /* Custom metric cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 1.2rem;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .metric-card-green {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        border-radius: 12px;
        padding: 1.2rem;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(17, 153, 142, 0.3);
    }
    
    .metric-card-orange {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        border-radius: 12px;
        padding: 1.2rem;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(245, 87, 108, 0.3);
    }
    
    .metric-card-blue {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        border-radius: 12px;
        padding: 1.2rem;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(79, 172, 254, 0.3);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        margin: 0.2rem 0;
    }
    
    .metric-label {
        font-size: 0.85rem;
        opacity: 0.9;
        font-weight: 500;
    }
    
    /* Prediction result cards */
    .result-card {
        border-radius: 12px;
        padding: 1.5rem;
        margin: 0.5rem 0;
        text-align: center;
        background: white;
        border: 1px solid #e9ecef;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    
    .result-card .value {
        font-size: 2.2rem;
        font-weight: 700;
    }
    
    .result-card .label {
        font-size: 0.85rem;
        color: #6c757d;
        font-weight: 500;
    }
    
    /* Risk badges */
    .risk-high {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 0.5rem 1.5rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 1rem;
        display: inline-block;
        box-shadow: 0 2px 10px rgba(245, 87, 108, 0.3);
    }
    
    .risk-medium {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        color: #333;
        padding: 0.5rem 1.5rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 1rem;
        display: inline-block;
        box-shadow: 0 2px 10px rgba(250, 112, 154, 0.3);
    }
    
    .risk-low {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 0.5rem 1.5rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 1rem;
        display: inline-block;
        box-shadow: 0 2px 10px rgba(17, 153, 142, 0.3);
    }
    
    /* Recommendation box */
    .recommendation-box {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 1.5rem;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #2c3e50;
        margin: 1.5rem 0 0.8rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e9ecef;
    }
    
    /* Mobile responsiveness */
    @media (max-width: 768px) {
        .stMarkdown h1 {
            font-size: 1.8rem !important;
        }
        .stMarkdown h2 {
            font-size: 1.4rem !important;
        }
        .stMarkdown h3 {
            font-size: 1.1rem !important;
        }
        .stMarkdown p, .stMarkdown li {
            font-size: 0.95rem !important;
        }
        .metric-value {
            font-size: 1.5rem !important;
        }
        .result-card .value {
            font-size: 1.6rem !important;
        }
        .stNumberInput label, .stSelectbox label {
            font-size: 0.9rem !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.3rem !important;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.8rem !important;
        }
        .risk-high, .risk-medium, .risk-low {
            font-size: 0.85rem !important;
            padding: 0.4rem 1rem !important;
        }
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 1.5rem;
        color: #6c757d;
        font-size: 0.8rem;
        border-top: 1px solid #e9ecef;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# LOAD MODEL AND ARTIFACTS
# =============================================================================

@st.cache_resource
def load_model_artifacts():
    """
    Load the pre-trained model, scaler, and feature columns.
    Uses Streamlit's caching to prevent reloading on every interaction.
    """
    try:
        # Load the trained model
        model = joblib.load('churn_prediction_model.pkl')
        
        # Load the scaler used for feature scaling
        scaler = joblib.load('scaler.pkl')
        
        # Load the feature columns for consistency
        feature_columns = joblib.load('feature_columns.pkl')
        
        # Load model metadata if available
        try:
            metadata = joblib.load('model_metadata.pkl')
        except:
            metadata = {}
        
        return model, scaler, feature_columns, metadata
    except FileNotFoundError as e:
        st.error(f"❌ Model files not found. Please ensure the following files exist:\n- churn_prediction_model.pkl\n- scaler.pkl\n- feature_columns.pkl")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading model artifacts: {str(e)}")
        st.stop()

# Load all artifacts
model, scaler, feature_columns, metadata = load_model_artifacts()

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def prepare_customer_data(customer_dict):
    """
    Prepare customer data for prediction by transforming it to match training data format.
    
    Args:
        customer_dict: Dictionary containing customer features
        
    Returns:
        DataFrame ready for prediction
    """
    # Create DataFrame from dictionary
    df = pd.DataFrame([customer_dict])
    
    # One-hot encode Geography
    df['Geography_Germany'] = (df['Geography'] == 'Germany').astype(int)
    df['Geography_Spain'] = (df['Geography'] == 'Spain').astype(int)
    # France is the baseline (when both Germany and Spain are 0)
    
    # Create Age Group features
    df['AgeGroup_30-45'] = ((df['Age'] >= 30) & (df['Age'] < 45)).astype(int)
    df['AgeGroup_45-60'] = ((df['Age'] >= 45) & (df['Age'] < 60)).astype(int)
    df['AgeGroup_60+'] = (df['Age'] >= 60).astype(int)
    
    # Create derived features
    df['IsZeroBalance'] = (df['Balance'] == 0).astype(int)
    df['InactiveWithMultipleProducts'] = ((df['IsActiveMember'] == 0) & (df['NumOfProducts'] > 2)).astype(int)
    
    # Drop original categorical columns
    df = df.drop(['Geography', 'Gender'], axis=1)
    
    # Ensure all expected columns are present
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    
    # Reorder columns to match training data
    df = df[feature_columns]
    
    # Scale numerical features
    numeric_features = [
        'CreditScore', 'Age', 'Tenure', 'Balance', 
        'NumOfProducts', 'EstimatedSalary'
    ]
    
    existing_numeric = [col for col in numeric_features if col in df.columns]
    if existing_numeric:
        df[existing_numeric] = scaler.transform(df[existing_numeric])
    
    return df

def predict_churn(customer_dict):
    """
    Make churn prediction for a single customer.
    
    Args:
        customer_dict: Dictionary containing customer features
        
    Returns:
        Tuple of (prediction, probability, risk_level)
    """
    customer_df = prepare_customer_data(customer_dict)
    
    prediction = model.predict(customer_df)[0]
    probability = model.predict_proba(customer_df)[0][1]
    
    if probability >= 0.7:
        risk_level = "High"
    elif probability >= 0.4:
        risk_level = "Medium"
    else:
        risk_level = "Low"
    
    return prediction, probability, risk_level

def get_recommendation(risk_level, customer_dict):
    """
    Generate personalized recommendation based on risk level and customer profile.
    """
    recommendations = {
        "High": """
            🔴 **Immediate Action Required**
            - 📞 Personal outreach from relationship manager
            - 🎁 Offer loyalty rewards or retention bonus
            - 📧 Send personalized retention email
            - 💰 Consider offering interest rate reduction or fee waiver
            - 📊 Review customer's product portfolio for upselling opportunities
        """,
        "Medium": """
            🟡 **Proactive Engagement Recommended**
            - 📱 Send personalized product recommendations
            - 📧 Regular engagement emails with relevant offers
            - 🎯 Targeted marketing campaigns based on behavior
            - 📝 Conduct customer satisfaction survey
            - 🔔 Monitor account activity for unusual patterns
        """,
        "Low": """
            🟢 **Standard Retention Strategy**
            - 📧 Continue regular customer communication
            - 🎉 Send birthday/anniversary greetings with offers
            - 📊 Keep track of satisfaction metrics
            - 💬 Maintain relationship through routine touchpoints
            - ⭐ Consider referral programs to increase loyalty
        """
    }
    
    personalized_note = ""
    if customer_dict.get('IsActiveMember', 1) == 0:
        personalized_note = "\n⚠️ Customer is inactive. Focus on re-engagement strategies."
    if customer_dict.get('NumOfProducts', 1) <= 1:
        personalized_note += "\n💡 Customer has limited product portfolio. Cross-selling opportunities exist."
    if customer_dict.get('Age', 30) > 50:
        personalized_note += "\n👴 Senior customer - consider retirement-friendly products."
    
    return recommendations.get(risk_level, "") + personalized_note

# =============================================================================
# SIDEBAR - SIMPLIFIED MODEL INFO
# =============================================================================

with st.sidebar:
    st.markdown("### 🏦 Customer Churn")
    st.markdown("---")
    
    # Top features
    st.markdown("**🔑 Key Features**")
    features = ["NumOfProducts", "Age", "Balance", "Geography", "Active Member"]
    for f in features:
        st.write(f"• {f}")
    
    st.markdown("---")

# =============================================================================
# MAIN CONTENT AREA
# =============================================================================

# Header
st.markdown("""
    <div style="text-align: center; padding: 0.5rem 0 1rem 0;">
        <h1 style="font-size: 2.2rem; color: #2c3e50;">🏦 Customer Churn Prediction</h1>
        <p style="font-size: 1.05rem; color: #6c757d;">
            Predict churn probability and take proactive retention actions
        </p>
    </div>
""", unsafe_allow_html=True)

# =============================================================================
# TABS
# =============================================================================

tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Batch", "📈 Dashboard"])

# =============================================================================
# TAB 1: PREDICT
# =============================================================================

with tab1:
    # Input section
    st.markdown("### Enter Customer Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**👤 Personal Information**")
        credit_score = st.number_input("Credit Score", 300, 850, 650, 5)
        geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.slider("Age", 18, 92, 35)
    
    with col2:
        st.markdown("**💳 Account Information**")
        tenure = st.slider("Tenure (Years)", 0, 10, 5)
        balance = st.number_input("Balance ($)", 0.0, 250000.0, 75000.0, 5000.0)
        num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
        has_cr_card = st.selectbox("Has Credit Card", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
        is_active = st.selectbox("Is Active Member", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
        estimated_salary = st.number_input("Estimated Salary ($)", 0.0, 200000.0, 100000.0, 10000.0)
    
    # Customer data
    customer_data = {
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': has_cr_card,
        'IsActiveMember': is_active,
        'EstimatedSalary': estimated_salary
    }
    
    # Predict button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_btn = st.button("🚀 Predict Churn Risk", use_container_width=True)
    
    # =============================================================================
    # RESULTS SECTION
    # =============================================================================
    
    if predict_btn:
        with st.spinner("Analyzing customer data..."):
            prediction, probability, risk_level = predict_churn(customer_data)
            
            st.markdown("---")
            st.markdown("### 📊 Prediction Results")
            
            # Result cards in a row
            r1, r2, r3, r4 = st.columns(4)
            
            with r1:
                st.markdown(f"""
                <div class="result-card">
                    <div class="label">Prediction</div>
                    <div class="value" style="color: {'#f5576c' if prediction == 1 else '#11998e'}">
                        {'⚠️ Churn' if prediction == 1 else '✅ Retain'}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            with r2:
                st.markdown(f"""
                <div class="result-card">
                    <div class="label">Churn Probability</div>
                    <div class="value" style="color: {'#f5576c' if probability > 0.4 else '#11998e'}">
                        {probability:.1%}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            with r3:
                st.markdown(f"""
                <div class="result-card">
                    <div class="label">Risk Level</div>
                    <div style="margin-top: 0.3rem;">
                        <span class="risk-{risk_level.lower()}">{risk_level}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            with r4:
                confidence = "High" if probability > 0.7 else "Medium" if probability > 0.4 else "Low"
                st.markdown(f"""
                <div class="result-card">
                    <div class="label">Confidence</div>
                    <div class="value" style="font-size: 1.5rem; color: {'#f5576c' if confidence == 'High' else '#f093fb' if confidence == 'Medium' else '#11998e'}">
                        {confidence}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            # Risk badge
            risk_icons = {"High": "🔴 High Risk - Immediate Action Needed", 
                         "Medium": "🟡 Medium Risk - Monitor Closely",
                         "Low": "🟢 Low Risk - Standard Monitoring"}
            st.markdown(f"### {risk_icons.get(risk_level, '')}")
            
            # Recommendation
            st.markdown("### 💡 Recommendation")
            rec = get_recommendation(risk_level, customer_data)
            st.markdown(f'<div class="recommendation-box">{rec}</div>', unsafe_allow_html=True)
            
            # Risk Gauge
            st.markdown("### 📊 Risk Gauge")
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Churn Risk Score", 'font': {'size': 16}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkgray"},
                    'bar': {'color': "#f5576c" if probability > 0.5 else "#11998e"},
                    'steps': [
                        {'range': [0, 40], 'color': "#d4edda"},
                        {'range': [40, 70], 'color': "#fff3cd"},
                        {'range': [70, 100], 'color': "#f8d7da"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)
            
            # Customer profile expander
            with st.expander("📋 View Customer Profile"):
                st.json(customer_data)

# =============================================================================
# TAB 2: BATCH PREDICTION
# =============================================================================

with tab2:
    st.markdown("### 📂 Batch Prediction")
    st.write("Upload a CSV file with customer data to get predictions for multiple customers.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(batch_df)} customers.")
            
            with st.expander("📋 Data Preview"):
                st.dataframe(batch_df.head(10), use_container_width=True)
            
            if st.button("🔮 Predict All", use_container_width=True):
                with st.spinner("Processing..."):
                    predictions, probabilities, risk_levels = [], [], []
                    
                    for _, row in batch_df.iterrows():
                        try:
                            pred, prob, risk = predict_churn(row.to_dict())
                            predictions.append(pred)
                            probabilities.append(prob)
                            risk_levels.append(risk)
                        except:
                            predictions.append(None)
                            probabilities.append(None)
                            risk_levels.append("Error")
                    
                    batch_df['Churn_Prediction'] = predictions
                    batch_df['Churn_Probability'] = probabilities
                    batch_df['Risk_Level'] = risk_levels
                    
                    st.markdown("---")
                    st.markdown("### 📊 Results")
                    
                    c1, c2, c3, c4 = st.columns(4)
                    valid = [p for p in predictions if p is not None]
                    with c1:
                        st.metric("Total", len(batch_df))
                    with c2:
                        st.metric("At Risk", sum(1 for p in valid if p == 1))
                    with c3:
                        st.metric("Safe", sum(1 for p in valid if p == 0))
                    with c4:
                        st.metric("Success", f"{(len(valid)/len(batch_df)*100):.1f}%")
                    
                    st.dataframe(batch_df, use_container_width=True, hide_index=True)
                    
                    csv = batch_df.to_csv(index=False)
                    st.download_button("📥 Download Results", csv, f"predictions_{datetime.now():%Y%m%d_%H%M%S}.csv", "text/csv")
                    
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

# =============================================================================
# TAB 3: DASHBOARD
# =============================================================================

with tab3:
    st.markdown("### 📈 Dashboard")
    st.info("📊 Dashboard coming soon - visualizations of churn patterns, feature importance, and model performance metrics.")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📊 Churn Rate", "20.37%")
    with col2:
        st.metric("👥 High Risk", "~15%")
    with col3:
        st.metric("🎯 Accuracy", "87.10%")

# =============================================================================
# FOOTER
# =============================================================================

st.markdown("""
<div class="footer">
    <p>🏦 Customer Churn Prediction System | Built with Streamlit & CatBoost</p>
    <p style="font-size: 0.7rem; color: #adb5bd;">© 2024 All Rights Reserved</p>
</div>
""", unsafe_allow_html=True)