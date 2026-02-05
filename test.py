# INSTALL THESE FIRST:

# pip install sentence-transformers faiss-cpu pypdf

from sentence_transformers import SentenceTransformer
import faiss
from pypdf import PdfReader
import numpy as np

# ----------------------------------------------------------

# 1. Load PDF and extract text

# ----------------------------------------------------------

def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text


pdf_text = load_pdf("sample.pdf")

# Split into small chunks (sentences)

chunks = pdf_text.split(". ")

# ----------------------------------------------------------

# 2. Load embedding model

# ----------------------------------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

# Get embeddings

chunk_embeddings = model.encode(chunks).astype("float32")

# ----------------------------------------------------------

# 3. Create FAISS Vector Index

# ----------------------------------------------------------

index = faiss.IndexFlatL2(chunk_embeddings.shape[1])
index.add(chunk_embeddings)

# ----------------------------------------------------------

# 4. Ask Question → Retrieve Relevant Text

# ----------------------------------------------------------

def ask_question(query):
   q_emb = model.encode([query]).astype("float32")
   distances, indices = index.search(q_emb, 3)  # top 3 results
print("\nTop Answers from Document:\n")
for i, idx in enumerate(indices[0]):
    print(f"{i+1}. {chunks[idx]}")

  
# ----------------------------------------------------------

# 5. TEST THE BOT

# ----------------------------------------------------------

ask_question("What are the major expenses?")


#new
# # Install required packages first

# # pip install flask transformers torch

# from flask import Flask, request, render_template_string
# from transformers import pipeline

# # Initialize Flask app

# app = Flask("test")

# # Load a conversational pipeline from Hugging Face

# chatbot = pipeline("conversational", model="microsoft/DialoGPT-medium")

# # HTML template for simple web page

# html_template = """

# <!DOCTYPE html>

# <html>
# <head>
#     <title>Simple Chatbot</title>
# </head>
# <body>
#     <h2>AI Chatbot</h2>
#     <form method="post">
#         Your Message: <input type="text" name="user_input" style="width:300px"/>
#         <input type="submit" value="Send"/>
#     </form>
#     {% if response %}
#     <p><b>Bot:</b> {{ response }}</p>
#     {% endif %}
# </body>
# </html>
# """

# @app.route("/", methods=["GET", "POST"])
# def chat():
# response = ""
# if request.method == "POST":
# user_input = request.form["user_input"]
# # Generate chatbot response
# result = chatbot(user_input)
# response = result[0]["generated_text"]
# return render_template_string(html_template, response=response)

# if **name** == "**main**":
# app.run(debug=True)
