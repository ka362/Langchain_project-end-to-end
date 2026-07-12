from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama


def main() -> None:
    print("=" * 50)
    print("LANGCHAIN - PROMPT TEMPLATE")
    print("=" * 50)

    # Connect LangChain with the local Ollama model.
    llm = ChatOllama(
        model="llama3",
        temperature=0
    )

    # Create one reusable prompt.
    # {patient_name} and {document_text} are placeholders.
    prompt_template = PromptTemplate.from_template(
        """
You are a medical claims assistant.

Read the document and answer the question.

Patient Name:
{patient_name}

Document:
{document_text}

Question:
What is the policy number for this patient?

Answer only with the policy number.
"""
    )

    # Fill the placeholders with actual values.
    formatted_prompt = prompt_template.invoke(
        {
            "patient_name": "John Smith",
            "document_text": (
                "Patient Name: John Smith. "
                "Policy Number: POL12345. "
                "Claim Amount: 45000."
            )
        }
    )

    print("\nFinal Prompt Sent to LLM:\n")
    print(formatted_prompt.text)

    # Send the completed prompt to the LLM.
    response = llm.invoke(formatted_prompt)

    print("\nLLM Response:\n")
    print(response.content)


if __name__ == "__main__":
    main()