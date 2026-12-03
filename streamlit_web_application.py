"""
Mini Project 1: AI Review & Content Analyzer — Streamlit App (Groq Optimized)
Run with: streamlit run project1_streamlit_app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

load_dotenv()

st.set_page_config(page_title="LCEL Review Analyzer (Groq)", page_icon="⚡", layout="centered")
st.title("⚡ AI Review & Content Analyzer")
st.caption("Powered by Groq LPU + LangChain LCEL")

# Sidebar for API key & model settings
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
    )
    model_name = st.selectbox(
        "Groq Model",
        [
            "openai/gpt-oss-120b",      # Fastest, highest free-tier rate limits
            "llama-3.3-70b-versatile",   # Higher reasoning quality
        ],
        index=0,
    )


@st.cache_resource
def get_chains(api_key: str, model_name: str):
    # Low temperature + max_tokens keeps outputs tight and saves TPM quota
    llm = ChatGroq(
        model=model_name,
        temperature=0.1,
        max_tokens=256,
        max_retries=2,
        api_key=api_key,
    )
    parser = StrOutputParser()

    # 1. Custom RunnableLambda to clean text
    cleaner = RunnableLambda(
        lambda data: {
            "text": " ".join(data["text"].strip().split()),
            "word_count": len(data["text"].strip().split()),
        }
    )

    # 2. Independent branches (strict prompts prevent Llama conversational filler)
    sentiment_chain = (
        ChatPromptTemplate.from_messages([
            ("system", "Return ONLY one word: Positive, Negative, or Mixed. No punctuation or explanation."),
            ("human", "{text}"),
        ])
        | llm
        | parser
    )
    keywords_chain = (
        ChatPromptTemplate.from_messages([
            ("system", "Extract 3 to 5 keywords as a comma-separated list. Return ONLY the list, nothing else."),
            ("human", "{text}"),
        ])
        | llm
        | parser
    )
    summary_chain = (
        ChatPromptTemplate.from_messages([
            ("system", "Summarize the text in one clear sentence. Return ONLY the sentence."),
            ("human", "{text}"),
        ])
        | llm
        | parser
    )

    parallel_chain = cleaner | RunnableParallel(
        original=RunnablePassthrough(),
        sentiment=sentiment_chain,
        keywords=keywords_chain,
        summary=summary_chain,
    )

    # 3. Sequential advice chain (supports .stream())
    advice_chain = (
        ChatPromptTemplate.from_messages([
            ("system", "Write 2 short, practical bulleted action items based on the analysis. Be concise."),
            ("human", "Sentiment: {sentiment}\nKeywords: {keywords}\nSummary: {summary}"),
        ])
        | llm
        | parser
    )

    return parallel_chain, advice_chain


sample_text = (
    "The course explanations were super clear and the exercises helped a lot, "
    "but the video audio was a bit quiet in module 3."
)

user_text = st.text_area(
    "Paste a customer review, feedback, or short text:",
    value=sample_text,
    height=140,
)

if st.button("Analyze Text", type="primary"):
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar.")
    elif not user_text.strip():
        st.warning("Please enter some text to analyze.")
    else:
        parallel_chain, advice_chain = get_chains(api_key, model_name)

        try:
            with st.spinner("Running parallel LCEL branches on Groq..."):
                analysis = parallel_chain.invoke({"text": user_text})

            # Display Parallel results
            col1, col2 = st.columns(2)
            col1.metric("Detected Sentiment", analysis["sentiment"].strip())
            col2.metric("Word Count", analysis["original"]["word_count"])

            st.subheader("Keywords")
            st.info(analysis["keywords"].strip())

            st.subheader("One-Sentence Summary")
            st.write(analysis["summary"].strip())

            # Stream the Sequential Advice step in real time
            st.subheader("Actionable Advice (Streamed)")
            st.write_stream(advice_chain.stream(analysis))

        except Exception as e:
            st.error(f"Groq API error (check your API key or rate limits): {e}")