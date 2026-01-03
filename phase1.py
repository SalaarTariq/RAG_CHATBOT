import os

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


# -------------------------------------------------
# Load environment variables from .env
# -------------------------------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found. Check your .env file.")
    st.stop()


# -------------------------------------------------
# Streamlit UI
# -------------------------------------------------
st.title("RAG Chatbot")

# Initialize message history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User input
prompt = st.chat_input("Pass your prompt here")

if prompt:
    # Store user message
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )
    st.chat_message("user").markdown(prompt)

    # Prompt template
    groq_sys_prompt = ChatPromptTemplate.from_template(
        """
        You are a helpful assistant.
        The user asked: {user_prompt}
        Answer clearly and concisely.
        """
    )

    # Groq LLM
    groq_chat = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=GROQ_API_KEY
    )

    # Chain
    chain = groq_sys_prompt | groq_chat | StrOutputParser()

    response = chain.invoke({"user_prompt": prompt})

    # Store assistant message
    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )
    st.chat_message("assistant").markdown(response)
