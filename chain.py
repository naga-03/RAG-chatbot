from typing import List
import os

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.llms import Ollama
from langchain_groq import ChatGroq

from prompt import SYSTEM_PROMPT
from session_memory import get_session_history
from vectorstore import get_vectorstore


def _get_llm():
    """
    Select LLM based on environment:
    - LLM_PROVIDER=groq -> Groq Chat model (requires GROQ_API_KEY)
    - otherwise uses local Ollama
    """
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()

    if provider == "groq":
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        return ChatGroq(model=model)

    # Default: Ollama
    ollama_model = os.getenv("OLLAMA_MODEL", "llama2")
    return Ollama(model=ollama_model)


def get_rag_chain(session_id: str) -> RunnableWithMessageHistory:
    """
    Assemble and return the RAG chain for the given session_id using LCEL.
    Components: Retriever, Prompt, LLM, Memory.
    """
    # Retriever
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_type="similarity", k=4)

    # Prompt that includes chat history
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("system", "Context:\n{context}"),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ]
    )

    # LLM (Ollama or Groq, depending on env)
    llm = _get_llm()

    # Chain using LCEL
    def format_docs(docs: List[Document]) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    # Extract question string from input for retriever
    def get_question_string(input_data) -> str:
        if isinstance(input_data, dict):
            return input_data.get("question", "")
        return str(input_data)

    # Build the RAG chain
    # RunnableWithMessageHistory will inject "history" into the input dict before it reaches this chain
    # We need to: 1) extract question for retriever, 2) get context, 3) preserve question and history for prompt
    def build_context(input_dict: dict) -> dict:
        question = get_question_string(input_dict)
        docs = retriever.invoke(question)
        # Build result dict - preserve all keys from input (including history if injected)
        result = dict(input_dict)  # Copy all keys including history
        result["context"] = format_docs(docs)
        result["question"] = question
        return result

    rag_chain = (
        RunnableLambda(build_context)
        | prompt
        | llm
        | StrOutputParser()
    )

    chain_with_history = RunnableWithMessageHistory(
        runnable=rag_chain,
        get_session_history=get_session_history,
        input_messages_key="question",
        history_messages_key="history",
        output_messages_key="answer",
    )

    return chain_with_history.with_config(configurable={"session_id": session_id})
