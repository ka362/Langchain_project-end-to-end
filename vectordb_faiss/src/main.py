db = FAISS.load_local(
    "models/faiss_db",
    embedding,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever()

docs = retriever.invoke(
    "What is policy number?"
)

print(docs[0].page_content)