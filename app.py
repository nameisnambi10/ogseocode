import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"

import streamlit as st
import pickle
import pandas as pd
import shap
import requests
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from bs4 import BeautifulSoup
from transformers import pipeline

# ------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------

st.set_page_config(
    page_title="AI SEO Intelligence Platform",
    page_icon="🚀",
    layout="wide"
)

# ------------------------------------------------
# UI STYLE
# ------------------------------------------------

st.markdown("""
<style>

.card{
padding:25px;
border-radius:12px;
background:rgba(255,255,255,0.03);
border:1px solid rgba(255,255,255,0.08);
transition:0.3s;
}

.card:hover{
transform:translateY(-5px);
box-shadow:0px 10px 25px rgba(0,0,0,0.5);
}

.center{
text-align:center;
}

</style>
""",unsafe_allow_html=True)

st.title("🚀 AI SEO Content Intelligence Platform")

page = st.radio("",["Home","SEO Analyzer","About"],horizontal=True)

# ------------------------------------------------
# LOAD MODEL
# ------------------------------------------------

@st.cache_resource
def load_model():

    with open("seo_model.pkl","rb") as f:
        package = pickle.load(f)

    model = package["model"]
    features = package["features"]

    explainer = shap.TreeExplainer(model)

    return model,features,explainer

model,feature_names,explainer = load_model()

# ------------------------------------------------
# LOAD GEN AI
# ------------------------------------------------

@st.cache_resource
def load_llm():

    generator = pipeline(
        "text2text-generation",
        model="google/flan-t5-large"
    )

    return generator

generator = load_llm()

# ------------------------------------------------
# FEATURE EXTRACTION
# ------------------------------------------------

def extract_features(title,description,keyword):

    title_len=len(title)
    desc_len=len(description)

    title_words=len(title.split())
    desc_words=len(description.split())

    kw_in_title=1 if keyword.lower() in title.lower() else 0
    kw_in_desc=1 if keyword.lower() in description.lower() else 0

    kw_density_title=title.lower().count(keyword.lower())/max(title_words,1)
    kw_density_desc=description.lower().count(keyword.lower())/max(desc_words,1)

    kw_pos_title=title.lower().find(keyword.lower()) if kw_in_title else -1

    title_desc_ratio=title_len/(desc_len+1)

    early_kw_score=kw_pos_title/(title_len+1)

    return [[
        title_len,
        desc_len,
        title_words,
        desc_words,
        kw_in_title,
        kw_in_desc,
        kw_density_title,
        kw_density_desc,
        kw_pos_title,
        title_desc_ratio,
        early_kw_score
    ]]

# ------------------------------------------------
# SCRAPE PAGES
# ------------------------------------------------

def scrape_pages(urls):

    texts=[]

    for url in urls:

        try:

            r=requests.get(url,headers={"User-Agent":"Mozilla"},timeout=10)

            soup=BeautifulSoup(r.text,"html.parser")

            paragraphs=soup.find_all("p")

            text=" ".join([p.get_text() for p in paragraphs])

            texts.append(text)

        except:

            texts.append("")

    return texts

# ------------------------------------------------
# METRICS
# ------------------------------------------------

def calculate_metrics(title,description,keyword):

    return{
        "Title Length":len(title),
        "Description Words":len(description.split()),
        "Keyword Frequency":title.lower().count(keyword.lower())
    }

def competitor_metrics(texts):

    title_lengths=[]
    desc_words=[]

    for t in texts:

        if t:
            words=t.split()

            title_lengths.append(len(words[:12]))
            desc_words.append(len(words[:30]))

    if len(title_lengths)==0:

        return{
        "Title Length":0,
        "Description Words":0,
        "Keyword Frequency":0
        }

    return{
        "Title Length":sum(title_lengths)/len(title_lengths),
        "Description Words":sum(desc_words)/len(desc_words),
        "Keyword Frequency":1
    }

# ------------------------------------------------
# SEO SCORE GAUGE
# ------------------------------------------------

def seo_score_meter(score):

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={'text': "SEO Score"},
        gauge={'axis':{'range':[0,100]},
               'bar':{'color':"#00cc96"}}
    ))

    st.plotly_chart(fig,use_container_width=True)

# ------------------------------------------------
# KEYWORD DIFFICULTY
# ------------------------------------------------

def keyword_difficulty_meter(keyword):

    difficulty=min(len(keyword.split())*25,100)

    fig=go.Figure(go.Indicator(
        mode="gauge+number",
        value=difficulty,
        title={'text':"Keyword Difficulty"},
        gauge={'axis':{'range':[0,100]}}
    ))

    st.plotly_chart(fig,use_container_width=True)

# ------------------------------------------------
# SERP RANK METER
# ------------------------------------------------

def serp_rank_meter(score):

    if score>=80:
        rank=3
    elif score>=60:
        rank=10
    elif score>=40:
        rank=20
    else:
        rank=50

    fig=go.Figure(go.Indicator(
        mode="gauge+number",
        value=rank,
        title={'text':"Predicted Google Rank"},
        gauge={'axis':{'range':[1,50]}}
    ))

    st.plotly_chart(fig,use_container_width=True)

# ------------------------------------------------
# SEPARATE CHARTS
# ------------------------------------------------

def show_seo_charts(your_metrics,comp_metrics):

    sns.set_style("dark")

    # TITLE LENGTH GRAPH
    fig1,ax1=plt.subplots()

    df1=pd.DataFrame({
        "Source":["You","Competitor"],
        "Value":[
            your_metrics["Title Length"],
            comp_metrics["Title Length"]
        ]
    })

    sns.barplot(data=df1,x="Source",y="Value",palette="viridis",ax=ax1)

    st.pyplot(fig1)

    st.write("Your Title Length:",your_metrics["Title Length"])
    st.write("Competitor Avg:",round(comp_metrics["Title Length"],2))


    # DESCRIPTION WORD GRAPH

    fig2,ax2=plt.subplots()

    df2=pd.DataFrame({
        "Source":["You","Competitor"],
        "Value":[
            your_metrics["Description Words"],
            comp_metrics["Description Words"]
        ]
    })

    sns.barplot(data=df2,x="Source",y="Value",palette="magma",ax=ax2)

    st.pyplot(fig2)

    st.write("Your Description Words:",your_metrics["Description Words"])
    st.write("Competitor Avg:",round(comp_metrics["Description Words"],2))

# ------------------------------------------------
# GEN AI
# ------------------------------------------------

def generate_content(keyword):

    title_prompt=f"Write a catchy SEO title under 60 characters about {keyword}"
    desc_prompt=f"Write a 150 character SEO meta description about {keyword}"

    title_result=generator(title_prompt,max_length=40)
    desc_result=generator(desc_prompt,max_length=80)

    title=title_result[0]["generated_text"]
    desc=desc_result[0]["generated_text"]

    return title,desc

# ------------------------------------------------
# HOME
# ------------------------------------------------

if page=="Home":

    st.markdown("<h2 class='center'>AI Powered SEO Analysis Platform</h2>",unsafe_allow_html=True)

    col1,col2,col3=st.columns(3)

    with col1:
        st.markdown("""
        <div class='card'>
        <h3>🤖 AI Ranking Prediction</h3>
        Predict ranking probability using machine learning.
        </div>
        """,unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='card'>
        <h3>🔍 Competitor Intelligence</h3>
        Compare your content with top ranking competitors.
        </div>
        """,unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class='card'>
        <h3>✨ AI Content Optimization</h3>
        Generate SEO optimized titles and descriptions.
        </div>
        """,unsafe_allow_html=True)

# ------------------------------------------------
# ABOUT
# ------------------------------------------------

elif page=="About":

    st.header("About This Platform")

    st.write("""
This platform combines:

• Machine Learning ranking prediction  
• Explainable AI  
• Competitor intelligence  
• Generative AI optimization
""")

# ------------------------------------------------
# SEO ANALYZER
# ------------------------------------------------

elif page=="SEO Analyzer":

    st.header("SEO Content Analyzer")

    with st.form("seo_form"):

        title=st.text_input("Title")
        keyword=st.text_input("Keyword")
        description=st.text_area("Description")

        analyze=st.form_submit_button("Analyze SEO")

    if analyze:

        features=extract_features(title,description,keyword)

        input_df=pd.DataFrame(features,columns=feature_names)

        prob=model.predict_proba(input_df)[0][1]

        score=int(prob*100)

        st.session_state["score"]=score
        st.session_state["title"]=title
        st.session_state["keyword"]=keyword
        st.session_state["description"]=description

    if "score" in st.session_state:

        score=st.session_state["score"]

        seo_score_meter(score)
        keyword_difficulty_meter(st.session_state["keyword"])
        serp_rank_meter(score)

        st.subheader("Enter Competitor URLs")

        with st.form("competitor_form"):

            url1=st.text_input("Competitor URL 1")
            url2=st.text_input("Competitor URL 2")
            url3=st.text_input("Competitor URL 3")

            analyze_comp=st.form_submit_button("Analyze Competitors")

        if analyze_comp:

            urls=[url1,url2,url3]

            texts=scrape_pages(urls)

            your_metrics=calculate_metrics(
                st.session_state["title"],
                st.session_state["description"],
                st.session_state["keyword"]
            )

            comp_metrics=competitor_metrics(texts)

            st.subheader("SEO Metric Comparison")

            show_seo_charts(your_metrics,comp_metrics)

            opt_title,opt_desc=generate_content(st.session_state["keyword"])

            st.subheader("Optimized Title")
            st.success(opt_title)

            st.subheader("Optimized Description")
            st.info(opt_desc)


