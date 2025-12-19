from dotenv import load_dotenv
import os
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core import embeddings
from langchain_pinecone import PineconeVectorStore


load_dotenv()

from langchain_classic import hub
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

def run_llm(query:str):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    docsearch = PineconeVectorStore(index_name=os.environ["PINECONE_INDEX_NAME"], embedding=embeddings)
    chat = ChatOpenAI(verbose=True, temperature=0)

    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    stuff_documents_chain = create_stuff_documents_chain(chat, retrieval_qa_chat_prompt)

    qa_retrieval = create_retrieval_chain(retriever=docsearch.as_retriever(), combine_docs_chain=stuff_documents_chain)

    result = qa_retrieval.invoke(input={"input":query})
    # new_result = {
    #     "query" : result["input"],
    #     "result": result["answer"],
    #     "source_documents": result["context"],
    # }

    return result


if __name__ == "__main__":
    res = run_llm(query="What is a Langchain Chain?")
    print(res["answer"])

