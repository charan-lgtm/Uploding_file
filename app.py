from flask import Flask, render_template, request, url_for, redirect, jsonify
import os
import uuid
import requests
import pdfplumber
import chromadb
from sentence_transformers import SentenceTransformer
from datetime import datetime
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from flask_sqlalchemy import SQLAlchemy

# --------------------
# Setup
# --------------------
app = Flask(__name__)

load_dotenv(dotenv_path=".env")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
print("DEBUG KEY:", OPENROUTER_API_KEY)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///uploads.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

upload_folder = 'uploads'
os.makedirs(upload_folder, exist_ok=True)

db = SQLAlchemy(app)

# --------------------
# Load model ONCE (IMPORTANT FIX)
# --------------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# --------------------
# DB Model
# --------------------
class Uploadfiles(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    stored_name = db.Column(db.String(255), nullable=False, unique=True)
    file_path = db.Column(db.String(500), nullable=False)
    file_type = db.Column(db.String(20))
    file_size = db.Column(db.Integer)
    processing_status = db.Column(db.String(20), default='Pending')
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)

# --------------------
# Helpers
# --------------------
def chunk_text(text, size=500, overlap=100):
    chunks = []
    for i in range(0, len(text), size - overlap):
        chunks.append(text[i:i + size])
    return chunks


def call_openrouter(prompt):
    try:
        import requests
        import os

        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise Exception("Missing OPENROUTER_API_KEY")

        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": "openai/gpt-4o-mini",
                "messages": [
                    {"role": "user", "content": prompt}
                ]
            }
        )

        data = response.json()

        print("LLM RAW RESPONSE:", data)  # 🔥 IMPORTANT DEBUG

        return data["choices"][0]["message"]["content"]

    except Exception as e:
        print("LLM ERROR:", e)
        return f"LLM failed: {str(e)}"
# --------------------
# Home
# --------------------
@app.route("/")
def home():
    return render_template("index.html")


# --------------------
# Upload + Process PDF
# --------------------
@app.route('/upload', methods=['POST'])
def upload_file():

    file = request.files['file']

    if file.filename == '':
        return "No file selected", 400

    if file.content_type != "application/pdf":
        return "Only PDF files allowed", 400

    original_filename = secure_filename(file.filename)
    unique_id = str(uuid.uuid4())
    stored_filename = f"{unique_id}_{original_filename}"
    file_path = os.path.join(upload_folder, stored_filename)

    file.save(file_path)

    # Save DB record
    new_file = Uploadfiles(
        filename=original_filename,
        stored_name=stored_filename,
        file_path=file_path,
        file_type=file.content_type,
        file_size=os.path.getsize(file_path),
        processing_status="Processing"
    )

    db.session.add(new_file)
    db.session.commit()

    # --------------------
    # Extract text
    # --------------------
    try:
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
    except Exception as e:
        return f"Invalid PDF: {str(e)}", 400

    # --------------------
    # Chunking
    # --------------------
    chunks = chunk_text(text)

    # --------------------
    # Embeddings
    # --------------------
    embeddings = model.encode(chunks)

    # --------------------
    # ChromaDB
    # --------------------
    client = chromadb.PersistentClient(path="./db")
    collection = client.get_or_create_collection(name="pdf_embeddings")

    for i, chunk in enumerate(chunks):
        collection.add(
            ids=[f"{new_file.id}_{i}"],
            embeddings=[embeddings[i].tolist()],
            documents=[chunk],
            metadatas=[{"file_id": new_file.id}]
        )

    new_file.processing_status = "Completed"
    db.session.commit()
    
    return redirect(url_for('home'))


# --------------------
# Ask endpoint (RAG)
# --------------------
@app.route('/ask', methods=["POST"])
def ask():
    try:
        question = request.json['question']

        query_embedding = model.encode(question).tolist()

        client = chromadb.PersistentClient(path="./db")
        collection = client.get_or_create_collection(name="pdf_embeddings")

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=3
        )

        context_chunks = results["documents"][0] if results["documents"] else []
        context = "\n".join(context_chunks)

        prompt = f"""
You are a strict QA assistant.

Rules:
- Use ONLY the provided context
- If context is insufficient, respond: "I don't know"

Context:
{context}

Question:
{question}
"""

        answer = call_openrouter(prompt)

        return jsonify({
            "answer": answer,
            "sources": context_chunks
        })

    except Exception as e:
        print("ASK ERROR:", e)
        return jsonify({"answer": str(e)}), 500

# --------------------
# Run
# --------------------
if __name__ == "__main__":
    with app.app_context():
        db.create_all()

    app.run(debug=True)