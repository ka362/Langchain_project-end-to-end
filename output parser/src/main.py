from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama


# This defines the exact output structure we expect.
class ClaimDetails(BaseModel):
    patient_name: str = Field(description="Patient name")
    policy_number: str = Field(description="Policy number")
    claim_amount: float = Field(description="Claim amount")


def main() -> None:
    print("=" * 50)
    print("LANGCHAIN - OUTPUT PARSER")
    print("=" * 50)

    llm = ChatOllama(
        model="llama3",
        temperature=0
    )

    # Converts the LLM output into a validated ClaimDetails object.
    parser = PydanticOutputParser(
        pydantic_object=ClaimDetails
    )

    document_text = """
Patient Name: John Smith
Policy Number: POL12345
Claim Amount: 45000
"""

    prompt = PromptTemplate(
        template="""
You are a medical claims extraction assistant.

Extract the requested fields from the document.

{format_instructions}

Document:
{document_text}
""",
        input_variables=["document_text"],
        partial_variables={
            "format_instructions": parser.get_format_instructions()
        }
    )

    # LangChain pipeline:
    # Prompt → LLM → Output Parser
    chain = prompt | llm | parser

    result = chain.invoke(
        {
            "document_text": document_text
        }
    )

    print("\nParsed Output:\n")
    print(result)

    print("\nPatient Name:")
    print(result.patient_name)

    print("\nPolicy Number:")
    print(result.policy_number)

    print("\nClaim Amount:")
    print(result.claim_amount)


if __name__ == "__main__":
    main()