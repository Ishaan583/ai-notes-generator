import streamlit as st
from pypdf import PdfReader
from groq import Groq

# NEW (NO FAISS)
from sentence_transformers import SentenceTransformer
import numpy as np

# Initialize
client = Groq(api_key=st.secrets.get("GROQ_API_KEY", "your_api_key_here"))
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

st.title("AI Notes Explainer (Mini-RAG)")

uploaded_file = st.file_uploader("Upload PDF Notes", type="pdf")

# ----------- RAG FUNCTIONS ------------

def chunk_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def create_embeddings(chunks):
    return embed_model.encode(chunks)

def retrieve_chunks(query, chunks, embeddings, k=3):
    query_vec = embed_model.encode([query])[0]

    similarities = np.dot(embeddings, query_vec) / (
        np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_vec)
    )

    top_k_idx = np.argsort(similarities)[-k:][::-1]
    return [chunks[i] for i in top_k_idx]

def ask_llm(context, prompt):
    full_prompt = f"""
Use ONLY the given context.

Context:
{context}

{prompt}
"""
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": full_prompt}]
    )
    return response.choices[0].message.content

# ----------- MAIN ------------

if uploaded_file:
    reader = PdfReader(uploaded_file)

    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted

    st.success("PDF Loaded Successfully")

    # RAG Setup
    chunks = chunk_text(text)
    embeddings = create_embeddings(chunks)

    st.info("Mini Vector DB Created (Embeddings)")

    style = st.selectbox(
        "Explanation Style",
        ["Normal", "Explain like I'm 10", "Professor Style", "YouTuber Style"]
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        explain_button = st.button("Explain Notes")

    with col2:
        quiz_button = st.button("Generate Quiz")

    with col3:
        flashcard_button = st.button("Generate Flashcards")

    keyword_button = st.button("Extract Keywords")
    exam_button = st.button("Predict Exam Questions")

    user_question = st.text_input("Ask anything from this PDF")

    # -------- FEATURES --------

    if explain_button:
        context = " ".join(retrieve_chunks("explain topic", chunks, embeddings))

        prompt = f"""
Explain in {style} style.

Also include:
- Difficulty
- Key Concepts
- Study Time
"""
        st.write(ask_llm(context, prompt))

    if quiz_button:
        context = " ".join(retrieve_chunks("quiz", chunks, embeddings))
        st.write(ask_llm(context, "Generate 5 quiz questions with answers."))

    if flashcard_button:
        context = " ".join(retrieve_chunks("flashcards", chunks, embeddings))
        st.write(ask_llm(context, "Create 5 flashcards."))

    if keyword_button:
        context = " ".join(retrieve_chunks("keywords", chunks, embeddings))
        st.write(ask_llm(context, "Extract important keywords."))

    if exam_button:
        context = " ".join(retrieve_chunks("exam questions", chunks, embeddings))
        st.write(ask_llm(context, "Generate 5 exam questions."))

    if user_question:
        context = " ".join(retrieve_chunks(user_question, chunks, embeddings))
        st.write(ask_llm(context, user_question))