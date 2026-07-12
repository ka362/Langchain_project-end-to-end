context = docs[0].page_content

prompt = f"""
Context:
{context}

Question:
What is policy number?
"""

response = llm.invoke(prompt)

print(response.content)