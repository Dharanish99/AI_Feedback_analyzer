import streamlit as st
import os
import pandas as pd
import json
import plotly.express as px
from groq import Groq
from dotenv import load_dotenv
import random
import time

# --- 0. ENVIRONMENT SETUP ---
load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")

# --- MODEL SELECTION ---
# Using a Groq model optimized for fast, structured JSON output
model = "openai/gpt-oss-120b" 

# --- GLOBAL VARIABLES (Mocked Persistence) ---
__app_id = os.environ.get('CANVAS_APP_ID', 'default-app-id')
MOCK_DATABASE = [] 
DB_COLLECTION_PATH = f"artifacts/{__app_id}/public/data/feedback_analysis"

@st.cache_resource
def initialize_groq_client():
    """Initializes the Groq client."""
    if not API_KEY:
        st.error("🚨 GROQ_API_KEY environment variable not found. Please set it.")
        return None
    try:
        client = Groq(api_key=API_KEY)
        return client
    except Exception as e:
        st.error(f"Error initializing Groq client: {e}")
        return None

groq_client = initialize_groq_client()

st.set_page_config(page_title="Ultimate AI Feedback Suite", layout="wide")
st.title("AI Feedback Analyzer")


# --- 1. MOCK FIREBASE FUNCTIONS (FOR PERSISTENCE) ---

def save_analysis_to_db(data):
    """Simulates saving a document to Firestore, adding a timestamp."""
    data['id'] = str(random.randint(10000, 99999))
    data['timestamp'] = time.time() # Ensure timestamp is always saved
    MOCK_DATABASE.append(data)
    st.session_state['data_updated'] = time.time()

def fetch_all_feedback():
    """Simulates fetching all documents for dashboard."""
    if not MOCK_DATABASE:
        for i in range(10):
             MOCK_DATABASE.append({
                'id': str(i),
                'timestamp': time.time() - (i * 86400 * random.uniform(1, 5)), 
                'feedback_original': f"Mock Feedback {i}: The {['billing', 'shipping', 'app feature', 'support'][i % 4]} is terrible/amazing.",
                'sentiment': random.choice(['Negative', 'Neutral', 'Positive']),
                'topic': random.choice(['Billing: Price', 'Shipping: Speed', 'App: Bug']),
                'urgency': random.randint(1, 5),
                'effort': random.randint(1, 5),
                'impact': random.randint(1, 5),
                'churn_risk': random.randint(1, 10),
                'root_cause': "Mock data for demonstration.",
                'escalation': random.choice(['L2 Support', 'Product Roadmap']),
                'feature_request': random.choice([True, False]),
                'response': "Mock response generated.",
             })

    return pd.DataFrame(MOCK_DATABASE)



def ultimate_analyze(feedback_text, response_style, persona, kb_content):
    """Generates comprehensive analysis and response using Groq."""
    if not groq_client:
        return [None] * 11 + ["Client not initialized."]
    
    system_prompt = (
        f"You are a 'Chief Product Officer' acting as a strategic analyst. The response must be in a **{response_style}** tone and adopt the **{persona}** persona. "
        "Your analysis MUST include the following structured fields:"
        "1. **Sentiment**: (Very Negative, Negative, Neutral, Positive, Very Positive). "
        "2. **Emotion**: The single strongest emotion (e.g., Frustration, Confusion, Delight, Anger). " 
        "3. **Granular Topic**: A specific category and sub-topic (e.g., 'E-commerce: Late Delivery'). "
        "4. **Urgency Score (1-5)**: 5 is 'Critical: Service is down' and 1 is 'Low: Minor feature suggestion'. " 
        "5. **Suggested Effort (1-5)**: Estimate of engineering effort to fix (5 is High, 1 is Low). " 
        "6. **Suggested Impact (1-5)**: Estimate of business impact if fixed (5 is High, 1 is Low). " 
        "7. **Churn Risk Score (1-10)**: 10 is 'Customer is highly likely to churn/cancel'. " 
        "8. **Root Cause**: A 1-2 sentence summary of the likely underlying reason for the issue. " 
        "9. **Escalation**: Suggested internal team for resolution (e.g., 'L2 Support', 'Billing Team', 'Product Roadmap'). " 
        "10. **Feature Request?**: Boolean (True/False) if the feedback contains a specific new feature request. "
        "11. **Response**: A professional, tailored reply, **GROUNDED** in the knowledge base content provided below. " 
        "Your final output MUST be a single JSON object with eleven keys: 'sentiment', 'emotion', 'topic', 'urgency', 'effort', 'impact', 'churn_risk', 'root_cause', 'escalation', 'feature_request', and 'response'."
    )
    
    rag_context = f"\n\n--- KNOWLEDGE BASE FOR GROUNDING ---\n{kb_content}\n\n--- CUSTOMER FEEDBACK ---\n"
    prompt = f"{rag_context}Analyze this customer feedback and generate all required outputs: '{feedback_text}'"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]

    try:
        response = groq_client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        
        analysis_data = json.loads(response.choices[0].message.content)
        
        # Validate and convert scores
        for key in ['urgency', 'effort', 'impact', 'churn_risk']:
            try:
                analysis_data[key] = int(analysis_data.get(key, 0))
            except (ValueError, TypeError):
                analysis_data[key] = 0 
        
        analysis_data['feature_request'] = bool(analysis_data.get('feature_request', False))

        # Return the 11 fields individually + None for error_message
        return (
            analysis_data.get('sentiment', 'N/A'),
            analysis_data.get('emotion', 'N/A'),
            analysis_data.get('topic', 'N/A'),
            analysis_data.get('urgency', 'N/A'),
            analysis_data.get('effort', 'N/A'),
            analysis_data.get('impact', 'N/A'),
            analysis_data.get('churn_risk', 'N/A'),
            analysis_data.get('root_cause', 'N/A'),
            analysis_data.get('escalation', 'N/A'),
            analysis_data.get('feature_request', 'N/A'), 
            analysis_data.get('response', 'Error generating response.'),
            None
        )
    
    except Exception as e:
        # Return 11 Nones + error message
        return [None] * 11 + [f"AI Processing Error on model '{model}': {e}"]


# --- 3. BATCH ANALYZER IMPLEMENTATION (FULLY FUNCTIONAL) ---

def run_batch_analysis(df, feedback_column, kb_content):
    """Runs the LLM analysis on every row of the uploaded DataFrame."""
    if not groq_client:
        st.error("Cannot run batch analysis: Groq client is not initialized.")
        return pd.DataFrame()

    st.info(f"Starting analysis for {len(df)} rows using {model}. This will take time and use API credits.")
    
    results = []
    total_rows = len(df)
    response_style = 'Direct and Data-Focused'
    persona = 'Batch Analyst'
    
    progress_bar = st.progress(0, text="Analyzing 0% complete...")

    for i, row in df.iterrows():
        feedback_text = row[feedback_column]
        
        # Call the full analysis 
        (sentiment, emotion, topic, urgency, effort, impact, churn_risk, 
         root_cause, escalation, feature_request, response, error) = ultimate_analyze(
            feedback_text, response_style, persona, kb_content
        )
        
        if not error:
            # Create a clean dictionary for the results
            row_data = {
                'feedback_original': feedback_text,
                'sentiment': sentiment,
                'emotion': emotion,
                'topic': topic,
                'urgency': urgency,
                'effort': effort,
                'impact': impact,
                'churn_risk': churn_risk,
                'root_cause': root_cause,
                'escalation': escalation,
                'feature_request': feature_request,
                'timestamp': time.time() # CRITICAL FIX: Adding timestamp to the batch data
            }
            results.append(row_data)
            # Simulate saving to DB
            save_analysis_to_db(row_data)
        
        # Update progress bar
        progress_percent = (i + 1) / total_rows
        progress_bar.progress(progress_percent, text=f"Analyzing {i+1}/{total_rows} rows complete...")

    st.success(f"Batch analysis complete! {len(results)}/{total_rows} successfully processed and scored.")
    progress_bar.empty()
    return pd.DataFrame(results)

# --- 4. EXECUTIVE SUMMARY GENERATION (Strategic Feature) ---

def generate_executive_summary(analysis_df):
    """Generates an executive summary and key recommendations using Groq (Strategic Feature)."""
    if not groq_client or analysis_df.empty:
        return "No data available for summary."

    # Aggregate key stats from the analyzed data
    stats = {
        "Total Feedback": len(analysis_df),
        "Average Urgency": analysis_df['urgency'].mean().round(1),
        "Average Churn Risk": analysis_df['churn_risk'].mean().round(1),
        "Top Negative Topic": analysis_df[analysis_df['sentiment'].str.contains('Negative')]['topic'].mode().iloc[0] if not analysis_df[analysis_df['sentiment'].str.contains('Negative')].empty else 'N/A',
        "Top Feature Request": analysis_df[analysis_df['feature_request'] == True]['topic'].mode().iloc[0] if not analysis_df[analysis_df['feature_request'] == True].empty else 'None Detected',
        "Top Quick Win": analysis_df[(analysis_df['effort'] <= 2) & (analysis_df['impact'] >= 4)]['topic'].head(1).iloc[0] if not analysis_df[(analysis_df['effort'] <= 2) & (analysis_df['impact'] >= 4)].empty else 'N/A'
    }

    prompt = (
        "Act as a business strategist. Analyze the following feedback statistics from the last period "
        "and generate a concise, 3-paragraph executive summary (Executive Summaries). "
        "The summary must include: 1) Overall health (based on average churn/urgency). 2) The single biggest threat/issue. 3) The most valuable 'Quick Win' recommendation. "
        f"\n\n--- AGGREGATE DATA ---\n{json.dumps(stats, indent=2)}\n\n--- FULL DATA SAMPLE (Top 5 rows for context) ---\n{analysis_df[['topic', 'urgency', 'impact']].head().to_markdown()}"
    )

    messages = [{"role": "user", "content": prompt}]

    try:
        response = groq_client.chat.completions.create(
            model=model,
            messages=messages,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error generating summary: {e}"


# --- 5. STREAMLIT UI LAYOUT ---

tab1, tab2 = st.tabs(["⚡️ Real-Time Analyzer & Ingestion", "📊 Strategic Dashboard & Automation"])

with tab1:
    st.header("Real-Time Analyzer & Ingestion (Cross-Platform Data Ingestion)")
    
    st.subheader("Knowledge Base for Grounding (RAG)")
    kb_content = st.text_area(
        "Paste relevant company FAQ, policy, or knowledge base articles here:",
        value="Our refund policy is 30 days for any physical product. For technical issues, always advise customers to report the issue to the L2 Support team with a screenshot. Competitor X has dark mode, we do not.",
        height=100,
        help="The AI will use this to generate a factually accurate and grounded response."
    )

    st.subheader("Agent Configuration & Persona")
    col_style, col_persona = st.columns(2)
    with col_style:
        response_style = st.selectbox("Select Response Tone:", ['Strategic & Direct', 'Empathetic & De-escalating', 'Friendly & Sales-Oriented'])
    with col_persona:
        persona = st.text_input("Define Agent Persona:", value="a Senior Customer Success Manager named Sarah.")

    st.markdown("---")
    
    st.header("Feedback Input (Simulated Ingestion)")
    feedback_input = st.text_area(
        "Paste Feedback or Ticket Summary here:",
        placeholder="Example: 'I'm furious! Your app is crashing every time I try to save. I want a refund now. I saw that Competitor X has a dark mode, why don't you?'",
        height=120
    )

    if st.button(f"Analyze, Score, and Save to DB ({model})", type="primary"):
        if not feedback_input:
            st.warning("Please enter some customer feedback.")
            st.stop()
        
        with st.spinner("Analyzing, Scoring, and Saving Data..."):
            (sentiment, emotion, topic, urgency, effort, impact, churn_risk, 
             root_cause, escalation, feature_request, ai_response, error_message) = ultimate_analyze(
                feedback_input, response_style, persona, kb_content
            )
        
        if error_message:
            st.error(f"Analysis Failed: {error_message}")
        else:
            # Package data for DB save (excluding the full response text for lighter storage)
            db_data = {
                'sentiment': sentiment, 'emotion': emotion, 'topic': topic, 'urgency': urgency, 
                'effort': effort, 'impact': impact, 'churn_risk': churn_risk, 'root_cause': root_cause, 
                'escalation': escalation, 'feature_request': feature_request, 'feedback_original': feedback_input
            }
            save_analysis_to_db(db_data)

            st.subheader("Analysis & Prioritization")
            
            col_sent, col_emotion, col_urgency, col_churn = st.columns(4)
            with col_sent: st.metric("Sentiment", sentiment)
            with col_emotion: st.metric("Emotion (A3)", emotion)
            with col_urgency: st.metric("Urgency (U)", f"{urgency}/5")
            with col_churn: st.metric("Churn Risk (A1)", f"{churn_risk}/10")
            
            st.markdown("---")
            
            st.subheader("Strategic Insights & Workflow")
            col_topic, col_cause, col_escalation, col_feature = st.columns(4)
            
            with col_topic: st.metric("Granular Topic", topic)
            with col_cause: st.metric("Root Cause (A2)", root_cause, help="The underlying business issue.")
            with col_escalation: st.metric("Escalation Path (R4)", escalation, help="Suggested next internal step.")
            with col_feature: st.metric("Feature Request? (A4)", feature_request)

            # Workflow Automation (Simulated Alert Trigger)
            if urgency is not None and urgency >= 4:
                st.error("🚨 CRITICAL ALERT TRIGGERED: High Urgency detected. Check the escalation path!")
                if st.button("Simulate JIRA/Slack Alert (Workflow Automation)"):
                    st.success(f"Task created for **{escalation}**.")

            st.markdown("---")
            
            st.subheader(f"AI-Generated & Grounded Response")
            ai_draft_response = st.text_area(
                "Response Draft:",
                value=ai_response,
                height=250
            )
            
            # Agent Tone Check (R3)
            if st.button("Check Response Tone (R3)"):
                st.info("Feature Placeholder: AI analyzes the draft above for brand voice consistency.")
                st.json({"Tone_Score": random.uniform(3.5, 5.0).round(1), "Persona_Adherence": "High", "Suggestion": "The suggested tone is appropriate for a C-level persona."})

with tab2:
    st.header("Strategic Dashboard & Automation")
    
    # Fetch historical data (Simulates querying Firestore for all documents)
    analysis_df = fetch_all_feedback()
    
    if analysis_df.empty:
        st.warning("No historical data to display. Please analyze some feedback in the other tab.")
    else:
        # --- CRITICAL FIX: Apply Preprocessing consistently ---
        display_df = analysis_df.copy() # Start with the historical data
        display_df['date'] = pd.to_datetime(display_df['timestamp'], unit='s', errors='coerce').dt.date
        display_df[['Topic_Category', 'Topic_Sub']] = display_df['topic'].str.split(': ', expand=True)

        # 1. Executive Summary (Strategic Feature)
        st.subheader("Executive Summary (Strategic Feature)")
        if st.button("Generate Executive Report", key='exec_summary', type="primary"):
            with st.spinner("Generating C-level summary using Groq..."):
                summary = generate_executive_summary(display_df)
                st.markdown(summary)
        
        st.markdown("---")

        # 2. Batch Analysis Uploader (Functional)
        st.subheader("Cross-Platform Data Ingestion (Batch Uploader)")
        kb_context_for_batch = st.text_area(
            "Knowledge Base Context for Batch Analysis:",
            value="Default KB policy for batch runs: Refund policy is 30 days. Contact L2 support for bugs.",
            height=60, key='batch_kb'
        )
        uploaded_file = st.file_uploader("Upload CSV file for batch analysis (Workflow Automation)", type="csv")
        
        
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            st.caption("Uploaded Data Preview:")
            st.dataframe(batch_df.head(3))
            
            feedback_column = st.selectbox("Select the column containing the customer feedback text:", batch_df.columns, key='batch_col')
            
            if st.button(f"Start Full AI Analysis on {len(batch_df)} Rows", key='start_batch', type="secondary"):
                processed_df = run_batch_analysis(batch_df, feedback_column, kb_context_for_batch)
                st.session_state['processed_batch_df'] = processed_df
            
            # Check if there is processed data from the current session run
            if 'processed_batch_df' in st.session_state and not st.session_state['processed_batch_df'].empty:
                 display_df = st.session_state['processed_batch_df'] # Switch to batch data
                 # CRITICAL FIX: Apply preprocessing to the new batch data immediately
                 display_df['date'] = pd.to_datetime(display_df['timestamp'], unit='s', errors='coerce').dt.date
                 display_df[['Topic_Category', 'Topic_Sub']] = display_df['topic'].str.split(': ', expand=True)


        # --- Visualizations & Prioritization (using the correct display_df) ---

        st.markdown("---")
        st.subheader("Trend Detection & Prioritization Dashboard")
        
        # Trend Detection (D2)
        trend_df = display_df.groupby('date', dropna=False)[['urgency', 'churn_risk']].mean().reset_index()
        fig_trend = px.line(
            trend_df.dropna(subset=['date']),
            x='date',
            y=['urgency', 'churn_risk'],
            title='Average Urgency and Churn Risk Over Time (Trend Detection)',
            labels={'value': 'Score', 'variable': 'Metric'}
        )
        st.plotly_chart(fig_trend, use_container_width=True)

        # Heatmap: Sentiment Over Topic (D1)
        st.subheader("Heatmap: Sentiment Over Topic (D1)")
        
        heatmap_data = display_df.groupby(['Topic_Category', 'sentiment']).size().reset_index(name='Count')
        fig_heatmap = px.density_heatmap(
            heatmap_data, 
            x="Topic_Category", 
            y="sentiment", 
            z="Count", 
            title="Density of Sentiment Across Key Topics"
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)

        # Prioritization Matrix & Filters (Scalability & Customization)
        st.subheader("Prioritization Grid & Filters")
        
        col_filt_1, col_filt_2, col_filt_3 = st.columns(3)
        min_urgency = col_filt_1.slider("Minimum Urgency Score", 1, 5, 4, key='f1')
        max_churn = col_filt_2.slider("Max Churn Risk", 1, 10, 8, key='f2')
        selected_topic = col_filt_3.multiselect("Filter by Topic", display_df['Topic_Category'].unique(), default=display_df['Topic_Category'].unique()[:2], key='f3')
        
        # Apply filters
        filtered_df = display_df[
            (display_df['urgency'] >= min_urgency) &
            (display_df['churn_risk'] <= max_churn) &
            (display_df['Topic_Category'].isin(selected_topic))
        ].copy() 
        st.info(f"Showing {len(filtered_df)} filtered feedback items.")

        # Calculate the Quadrant
        filtered_df['Priority_Quadrant'] = filtered_df.apply(
            lambda row: 'Quick Wins' if row['effort'] <= 2 and row['impact'] >= 4 else 
                         'Big Bets' if row['effort'] > 3 and row['impact'] >= 4 else 
                         'Must-Dos' if row['effort'] <= 2 and row['impact'] < 3 else 
                         'Time Sinks', axis=1
        )
        
        fig_matrix = px.scatter(
            filtered_df, 
            x='effort', 
            y='impact', 
            color='Priority_Quadrant', 
            hover_data={'feedback_original': True, 'topic': False, 'urgency': True, 'churn_risk': True},
            title='Product Prioritization Matrix (Effort vs. Impact)',
            labels={'effort': 'Suggested Effort (1=Low, 5=High)', 'impact': 'Suggested Impact (1=Low, 5=High)'}
        )
        st.plotly_chart(fig_matrix, use_container_width=True)
        
        st.subheader("Prioritized Data Table")
        st.dataframe(filtered_df[['feedback_original', 'sentiment', 'Topic_Category', 'urgency', 'churn_risk', 'effort', 'impact', 'Priority_Quadrant', 'escalation', 'feature_request']].sort_values(by=['urgency', 'churn_risk'], ascending=False).head(10))
