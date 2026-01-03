import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain.indexes import VectorstoreIndexCreator
from langchain.chains import RetrievalQA

# ------------------------------
# Load environment variables
# ------------------------------
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found. Check your .env file.")
    st.stop()

# ------------------------------
# Streamlit UI
# ------------------------------
st.title("RAG Chatbot")
st.write("Type a prompt below to chat with the assistant. Optionally, provide a PDF for retrieval-based answers.")

# Initialize session state for messages
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ------------------------------
# User input
# ------------------------------
prompt = st.chat_input("Type your prompt here...")

# Optional: upload PDF for RAG
uploaded_file = st.file_uploader("Upload a PDF for retrieval (optional)", type="pdf")

# ------------------------------
# Helper function to create vectorstore from PDF
# ------------------------------
@st.cache_resource
def get_vectorstore(_file_path: str):
    loaders = [PyPDFLoader(_file_path)]
    vectorstore = VectorstoreIndexCreator(
        embedding=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"),
        text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    ).from_loaders(loaders)
    return vectorstore

# ------------------------------
# Process the prompt
# ------------------------------
if prompt:
    # Store user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").markdown(prompt)

    # Initialize Groq LLM
    groq_chat = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=GROQ_API_KEY
    )

    # ------------------------------
    # Use RAG if PDF uploaded, otherwise simple LLM
    # ------------------------------
    if uploaded_file:
        try:
            # Save the uploaded file to a temporary path with absolute path
            temp_dir = tempfile.gettempdir()
            temp_pdf_path = os.path.join(temp_dir, f"temp_{uploaded_file.name}")
            with open(temp_pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # Create vectorstore and run RAG
            with st.spinner(f"Processing '{uploaded_file.name}' and generating response..."):
                vectorstore = get_vectorstore(temp_pdf_path)
                if vectorstore:
                    # Custom prompt to tell LLM about the document context
                    from langchain.prompts import PromptTemplate
                    
                    rag_prompt = PromptTemplate(
                        template="""You are a helpful assistant answering questions based on an uploaded PDF document.
                        
Use the following context from the document to answer the user's question. 
If the answer is not in the context, say "I couldn't find that information in the uploaded document."

Context from the PDF:
{context}

User's Question: {question}

Answer based on the document:""",
                        input_variables=["context", "question"]
                    )
                    
                    rag_chain = RetrievalQA.from_chain_type(
                        llm=groq_chat,
                        chain_type="stuff",
                        retriever=vectorstore.vectorstore.as_retriever(),
                        chain_type_kwargs={"prompt": rag_prompt}
                    )
                    response = rag_chain.invoke({"query": prompt})["result"]
                else:
                    response = "Failed to create vectorstore from PDF."
        except Exception as e:
            response = f"Error processing PDF: {e}"
    else:
        # Simple LLM response (no PDF)
        groq_sys_prompt = ChatPromptTemplate.from_template(
            """
            You are a helpful assistant.
            The user asked: {user_prompt}
            Answer clearly and concisely.
            """
        )
        simple_chain = groq_sys_prompt | groq_chat | StrOutputParser()
        response = simple_chain.invoke({"user_prompt": prompt})

    # Display the single response
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.chat_message("assistant").markdown(response)
