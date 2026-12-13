import requests
import numpy as np
from pathlib import Path

OLLAMA="http://localhost:11434"
EMBED_MODEL="nomic-embed-text"
CHAT_MODEL="qwen3:4b-instruct"

def embed_text(texts):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts})
    return np.array(r.json()["embeddings"])
def ask_llm(prompt):
    r = requests.post(f"{OLLAMA}/api/chat", json=
        {"model": CHAT_MODEL,"stream": False,
        "messages": [{"role": "user", "content": prompt}],
    })
    return r.json()["message"]["content"]

# print(ask_llm("Hello, how are you?"))

chunks = []
for file in Path("docs").glob("*.md"):
    chunks+= [p.strip() for p in file.read_text(encoding="utf-8").split("\n\n") if p.strip()]
    
chunk_vector = embed_text(chunks)
print(f"Indexed {len(chunks)} chunks\n") 
# print("First chunk:", chunks[0] if chunks else "No chunks found")

def retrieve(question,k=3):
    question_vector = embed_text([question])[0]
    scores = chunk_vector @ question_vector / np.linalg.norm(chunk_vector, axis=1) / np.linalg.norm(question_vector)
    return [(chunks[i], scores[i]) for i in np.argsort(scores)[::-1][:k]]  

while True:
    question = input("type 'exit' or 'quit' to exit\n Ask: ")
    if question.lower() in ["exit", "quit"]:
        print("Goodbye! RAG application closed.")
        break
    
    results = retrieve(question)
    context = "\n\n".join(text for text, score in results)
    
    prompt=f"""
    Answer the question based on the context below. If the question can't be answered using the context, say "I don't know"."
    
Context:
{context}

Question: {question}"""
    print("\n"+ ask_llm(prompt) + "\n" )