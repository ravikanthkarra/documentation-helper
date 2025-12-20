from typing import Any, Dict, List
from dotenv import load_dotenv
import os
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core import embeddings
from langchain_core.tools import retriever
from langchain_pinecone import PineconeVectorStore
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever

# from main import prompt


load_dotenv()

from langchain_classic import hub
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

def run_llm(query:str, chat_history: List[Dict[str, Any]]=[]):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    docsearch = PineconeVectorStore(index_name=os.environ["PINECONE_INDEX_NAME"], embedding=embeddings)
    chat = ChatOpenAI(verbose=True, temperature=0)

    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    stuff_documents_chain = create_stuff_documents_chain(chat, retrieval_qa_chat_prompt)

    rephrase_prompt = hub.pull("langchain-ai/chat-langchain-rephrase")
    history_aware_retriever = create_history_aware_retriever(
        llm=chat, retriever=docsearch.as_retriever(), prompt=rephrase_prompt
    )

    # qa_retrieval = create_retrieval_chain(retriever=docsearch.as_retriever(), combine_docs_chain=stuff_documents_chain)
    qa_retrieval = create_retrieval_chain(retriever=history_aware_retriever, combine_docs_chain=stuff_documents_chain)

    result = qa_retrieval.invoke(input={"input":query, "chat_history": chat_history})
    # new_result = {
    #     "query" : result["input"],
    #     "result": result["answer"],
    #     "source_documents": result["context"],
    # }

    return result


if __name__ == "__main__":
    res = run_llm(query="What is a Langchain Chain?")
    print(res["answer"])

