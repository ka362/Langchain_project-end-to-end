from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama


def main() -> None:
    print("=" * 50)
    print("LANGCHAIN - CHAINS")
    print("=" * 50)

    # Local LLM through Ollama
    llm = ChatOllama(
        model="llama3",
        temperature=0
    )

    # Reusable prompt
    prompt = PromptTemplate.from_template(
        """
You are a medical claims assistant.

Document:
{document_text}

Question:
{question}

Answer only from the document.
"""
    )

    # Converts AIMessage output into normal string
    parser = StrOutputParser()

    # Chain means:
    # Prompt -> LLM -> Output Parser
    chain = prompt | llm | parser

    result = chain.invoke(
        {
            "document_text": (
                "Patient Name: John Smith. "
                "Policy Number: POL12345. "
                "Claim Amount: 45000."
            ),
            "question": "What is the policy number?"
        }
    )

    print("\nFinal Answer:\n")
    print(result)


if __name__ == "__main__":
    main()