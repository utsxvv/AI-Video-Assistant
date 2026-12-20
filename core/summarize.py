from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
import os

def get_llm():
    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.3
    )

def split_transcript(transcript: str) -> list:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    return text_splitter.split_text(transcript)

def summarize_transcript(transcript: str) -> str:
    llm = get_llm()

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", "Summarize the following transcript into a concise summary, highlighting the key points and main ideas. Ensure that the summary is clear and easy to understand."),
            ("user", "{text}")
        ]
    )

    chain = prompt_template | llm | StrOutputParser()

    chunks = split_transcript(transcript)

    chunks_summaries = [chain.invoke({"text": chunk}) for chunk in chunks]

    final_summary = "\n".join(chunks_summaries)

    final_prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an expert summarizer. Please combine the following summaries into a single, coherent summary that captures the essence of the original transcript."),
            ("user", "{summaries}")
        ]
    )

    final_chain = (
        RunnablePassthrough() | RunnableLambda(lambda x: {"text": x}) | final_prompt_template | llm | StrOutputParser()
    )

    return final_chain.invoke(final_summary)

def generate_title(transcript: str) -> str:
    llm = get_llm()

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", "Generate a concise and descriptive title for the following transcript."),
            ("user", "{text}")
        ]
    )

    chain = prompt_template | llm | StrOutputParser()

    return chain.invoke(transcript[:2000])