import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

def process_pdf_and_get_chain(pdf_path: str):
    """
    Takes a PDF path, chunks it, embeds it, stores it in ChromaDB,
    and returns a runnable retrieval chain.
    """
    
    # 1. Load the PDF
    print("🤖 Loading PDF...")
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    
    # 2. Chunking (Splitting text into manageable pieces)
    # chunk_overlap ensures sentences split across boundaries don't lose context
    print("✂️ Chunking document...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(docs)
    
    # 3. Vector Embeddings & Vector DB Storage
    print("🧠 Generating embeddings and saving to ChromaDB...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # We use an in-memory Chroma database for simplicity, but you can persist it on disk too
    vector_store = Chroma.from_documents(documents=splits, embedding=embeddings)
    
    # 4. Create the Retriever
    # search_kwargs={"k": 3} means grab the top 3 most relevant chunks
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    
    # 5. LLM Setup & Prompt Engineering
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    system_prompt = (
        "You are an expert assistant specialized in analyzing documents.\n"
        "Answer the user's question using ONLY the provided context below. "
        "If you do not know the answer or if it's not in the context, say "
        "'I cannot find the answer in the provided document.' Do not make things up.\n\n"
        "Context:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # 6. Build the final RAG Chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    print("✅ RAG Chain successfully initialized!")
    return rag_chain

# Quick local test block
if __name__ == "__main__":
    # Replace with a path to a real sample PDF on your machine to test
    sample_pdf = "sample.pdf" 
    if os.path.exists(sample_pdf):
        chain = process_pdf_and_get_chain(sample_pdf)
        response = chain.invoke({"input": "What is the main summary of this document?"})
        print("\n--- AI Response ---")
        print(response["answer"])