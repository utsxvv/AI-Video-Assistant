from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
import os

def get_llm():
    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.3
    )

def build_chain(system_prompt: str):
    llm = get_llm()

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("user", "{text}")
        ]
    )

    return prompt_template | llm | StrOutputParser()

def extract_action_items(transcript: str) -> str:
    chain = build_chain(
        "You are an expert meeting analyst. From the following transcript "
        "extract all action items. For each provide: \n"
        "- A concise description of the action item\n"
        "- The person responsible for the action item\n"
        "- The due date for the action item\n"
        "Format as a bulleted list, with each action item on a new line. "
        "If there are no action items, respond with 'No action items found.'"
    )

    return chain.invoke(transcript)

def extract_key_decisions(transcript: str) -> str:
    chain = build_chain(
        "You are an expert meeting analyst. From the following transcript "
        "extract all key decisions made during the meeting. For each decision, "
        "provide a concise description and any relevant context or rationale. "
        "Format as a bulleted list, with each decision on a new line. "
        "If there are no key decisions, respond with 'No key decisions found.'"
    )

    return chain.invoke(transcript)

def extract_questions(transcript: str) -> str:
    chain = build_chain(
        "You are an expert meeting analyst. From the following transcript "
        "extract all questions raised during the meeting. For each question, "
        "provide a concise description and any relevant context or details. "
        "Format as a bulleted list, with each question on a new line. "
        "If there are no questions, respond with 'No questions found.'"
    )

    return chain.invoke(transcript)