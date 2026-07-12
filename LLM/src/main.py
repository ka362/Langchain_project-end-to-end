from langchain_ollama import ChatOllama


def main() -> None:
    print("=" * 50)
    print("LANGCHAIN - LLM BASICS")
    print("=" * 50)

    # Connect LangChain to the local Llama model running through Ollama.
    llm = ChatOllama(
        model="llama3",
        temperature=0
    )

    # Send a question to the model.
    response = llm.invoke(
        "Explain LangChain in three simple lines."
    )

    # ChatOllama returns an AIMessage object.
    # The actual model answer is inside response.content.
    print("\nLLM Response:\n")
    print(response.content)


if __name__ == "__main__":
    main()