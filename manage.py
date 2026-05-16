import streamlit as st
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import pandas as pd
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# 1. Page Configuration
st.set_page_config(page_title="Sentiment Intelligence AI", page_icon="🧠", layout="wide")

# 2. Professional Styling
st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
        font-weight: bold;
    }
    .stTextArea>div>div>textarea {
        background-color: #f8f9fa;
    }
    </style>
    """, unsafe_allow_html=True)

# 3. Resource Loading
@st.cache_resource
def load_resources():
    nltk.download('vader_lexicon', quiet=True)
    return SentimentIntensityAnalyzer()

sia = load_resources()

# 4. Header
st.title("🧠 Sentiment Intelligence Dashboard")
st.subheader("Real-time emotional analysis for text and datasets")

tab1, tab2 = st.tabs(["🎯 Single Text Analysis", "📁 Batch CSV Analysis"])

# --- TAB 1: SINGLE TEXT (WITH FORM BUTTON) ---
with tab1:
    with st.form("sentiment_form"):
        user_input = st.text_area("Enter your text below:", placeholder="Paste your feedback or review here...", height=150)
        submit_button = st.form_submit_button(label="🔍 Check Sentiment")

    if submit_button and user_input:
        scores = sia.polarity_scores(user_input)
        compound = scores['compound']
        
        # UI Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        # Logic for professional labels
        if compound >= 0.05:
            res, color = "POSITIVE", "green"
        elif compound <= -0.05:
            res, color = "NEGATIVE", "red"
        else:
            res, color = "NEUTRAL", "gray"

        col1.metric("VERDICT", res)
        col2.metric("POS", f"{scores['pos']:.2f}")
        col3.metric("NEU", f"{scores['neu']:.2f}")
        col4.metric("NEG", f"{scores['neg']:.2f}")

        # Visual Gauge
        st.write(f"**Emotional Intensity Score:** {compound}")
        st.progress((compound + 1) / 2)
    elif submit_button and not user_input:
        st.warning("Please enter some text first!")

# --- TAB 2: BATCH CSV ANALYSIS ---
with tab2:
    st.info("Upload a CSV file to analyze thousands of rows at once.")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        text_col = st.selectbox("Which column contains the text?", df.columns)
        
        if st.button("🚀 Run Batch Analysis"):
            with st.spinner("Processing large dataset..."):
                # Analysis logic
                df['compound'] = df[text_col].astype(str).apply(lambda x: sia.polarity_scores(x)['compound'])
                df['Sentiment'] = df['compound'].apply(lambda c: 'Positive' if c >= 0.05 else ('Negative' if c <= -0.05 else 'Neutral'))
                
                # Layout
                c1, c2 = st.columns([1, 1])
                with c1:
                    fig = px.pie(df, names='Sentiment', title="Sentiment Distribution",
                                 color='Sentiment', color_discrete_map={'Positive':'#28a745','Neutral':'#6c757d','Negative':'#dc3545'},
                                 hole=0.5)
                    st.plotly_chart(fig, use_container_width=True)
                
                with c2:
                    st.write("### ☁️ Key Phrases (Word Cloud)")
                    all_text = " ".join(df[text_col].astype(str))
                    wordcloud = WordCloud(background_color="white", width=800, height=400, colormap='viridis').generate(all_text)
                    fig_wc, ax = plt.subplots()
                    ax.imshow(wordcloud, interpolation='bilinear')
                    ax.axis("off")
                    st.pyplot(fig_wc)

                st.success("Analysis Complete!")
                st.dataframe(df[[text_col, 'Sentiment', 'compound']], use_container_width=True)
                
                # CSV Export
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("📥 Download Results", data=csv, file_name="analysis_results.csv", mime="text/csv")

st.divider()
st.caption("Privacy Note: No data is stored. All processing happens in-memory for your session only.")