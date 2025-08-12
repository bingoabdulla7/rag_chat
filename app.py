"""
Streamlit HR Policy RAG Chatbot — polished UI + persistent memory (WhatsApp style)
"""

import os
import time
from datetime import datetime
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

# LangChain imports
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# ----------------------------
# Config
# ----------------------------
APP_DIR = Path(__file__).parent
PDF_NAME = "request.pdf"
VECTOR_DIR = APP_DIR / "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120
RETRIEVER_K = 4

# load .env
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found. Set it in a .env file.")
    st.stop()

st.set_page_config(page_title="HR Policy Chatbot", layout="wide")

st.markdown(
    """
    <style>
    .chat-wrap {
        max-width: 700px;
        margin: auto;
        background-color: #ece5dd; /* WhatsApp background */
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }

    .chat-container {
        height: 500px;
        overflow-y: auto;
        padding: 10px;
        background: url('https://i.ibb.co/0j9zYhB/whatsapp-bg.png');
        background-size: cover;
        border-radius: 10px;
        display: flex;
        flex-direction: column;
        gap: 8px;
    }

    .bubble {
        max-width: 70%;
        padding: 10px 14px;
        border-radius: 7.5px;
        font-size: 14px;
        line-height: 1.4;
        word-wrap: break-word;
        position: relative;
    }

    .bubble.user {
        background-color: #dcf8c6; /* light green */
        align-self: flex-end;
    }

    .bubble.bot {
        background-color: #f0f0f0; /* light grey */
        align-self: flex-start;
    }

    .meta {
        font-size: 10px;
        color: #999;
        margin-top: 4px;
        text-align: right;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ----------------------------
# Cached vectorstore builder
# ----------------------------
@st.cache_resource(show_spinner=False)
def get_vectorstore(pdf_path: str, persist_dir: str):
    loader = PyMuPDFLoader(pdf_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    docs = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    persist_dir = str(persist_dir)
    if Path(persist_dir).exists() and any(Path(persist_dir).iterdir()):
        vectordb = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    else:
        vectordb = Chroma.from_documents(documents=docs, embedding=embeddings, persist_directory=persist_dir)
        vectordb.persist()
    return vectordb

# ----------------------------
# Session state init
# ----------------------------
if "vectordb" not in st.session_state:
    pdf_file = APP_DIR / PDF_NAME
    if not pdf_file.exists():
        st.error(f"{PDF_NAME} not found.")
        st.stop()
    with st.spinner("Indexing PDF (only first run)..."):
        st.session_state.vectordb = get_vectorstore(str(pdf_file), str(VECTOR_DIR))

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history",
        input_key="question",
        output_key="answer",
        return_messages=True
    )

if "qa" not in st.session_state:
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model="llama3-8b-8192",
        temperature=0
    )
    retriever = st.session_state.vectordb.as_retriever(search_kwargs={"k": RETRIEVER_K})
    st.session_state.qa = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=st.session_state.memory,
        return_source_documents=True,
        output_key="answer",
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

# ----------------------------
# UI CSS (WhatsApp style)
# ----------------------------
st.markdown(
    """
    <style>
    .chat-wrap { max-width: 1100px; margin: 12px auto; }
    .chat-container { height: 70vh; overflow-y: auto; padding: 18px; border-radius: 12px;
                      border: 1px solid #eee; background: #fff }
    .bubble { padding: 12px 16px; border-radius: 14px; margin: 6px 0;
              box-shadow: 0 1px 3px rgba(0,0,0,0.08); max-width: 78%; word-wrap: break-word; }
    .user { background: #dcf8c6; margin-left: auto; border-bottom-right-radius: 4px; }
    .bot { background: #f2f4f7; margin-right: auto; border-bottom-left-radius: 4px; }
    .meta { font-size: 11px; color: #6b7280; margin-top: 4px; text-align: right; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------
# Header + Chat display (fixed container)
# ----------------------------
chat_html = """
<div class='chat-wrap'>
    <h2>📄 HR Policy Chatbot</h2>
    <p style='color:#374151'>
        Ask questions about the HR policies in <code>request.pdf</code>.
    </p>
    <div id='chat' class='chat-container'>
"""

for m in st.session_state.messages:
    role_class = "user" if m["role"] == "user" else "bot"
    chat_html += f"<div class='bubble {role_class}'>{m['text']}<div class='meta'>{m['ts']}</div></div>"

chat_html += """
    </div>
</div>

<script>
    var chatDiv = document.getElementById('chat');
    chatDiv.scrollTop = chatDiv.scrollHeight;
</script>
"""

st.markdown(chat_html, unsafe_allow_html=True)

# ----------------------------
# Message appender
# ----------------------------
def append_message(role: str, text: str):
    st.session_state.messages.append({
        "role": role,
        "text": text,
        "ts": datetime.now().strftime("%I:%M %p")
    })

# ----------------------------
# Input handler
# ----------------------------
if hasattr(st, "chat_input"):
    user_q = st.chat_input("Type a question about HR policies...")
else:
    user_q = st.text_input("Type a question about HR policies...")

if user_q:
    append_message("user", user_q)

    with st.spinner("Thinking..."):
        try:
            result = st.session_state.qa({"question": user_q})
            answer = result.get("answer")
        except Exception as e:
            answer = f"Error: {e}"

    append_message("bot", answer)
    st.rerun()

# ----------------------------
# Scroll to bottom
# ----------------------------
st.markdown(
    """
    <script>
    const chat = document.getElementById('chat');
    if (chat) { chat.scrollTop = chat.scrollHeight; }
    </script>
    """,
    unsafe_allow_html=True,
)
