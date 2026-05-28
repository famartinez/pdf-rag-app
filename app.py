import streamlit as st
import os
from rag_backend import process_pdf_and_get_chain

st.set_page_config(page_title="AI Document Q&A", page_icon="📄", layout="centered")

st.title("📄 AI-Powered Document Q&A")
st.write("Upload a PDF document and ask questions directly to its content using RAG.")

# Initialize session state for the RAG chain and chat history
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for PDF upload
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    
    if uploaded_file is not None:
        # Save the uploaded file temporarily to disk so PyPDFLoader can read it
        temp_file_path = os.path.join("temp_uploaded.pdf")
        with open(temp_file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        with st.spinner("Processing PDF (Extracting, Chunking, Embedding)..."):
            try:
                # Build the RAG chain and store it in the session
                st.session_state.rag_chain = process_pdf_and_get_chain(temp_file_path)
                st.success("Document processed successfully!")
            except Exception as e:
                st.error(f"Error processing file: {e}")

# Main Chat Interface
if st.session_state.rag_chain is None:
    st.info("Please upload a PDF document in the sidebar to start chatting.")
else:
    # Display previous chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept user input
    if user_query := st.chat_input("Ask something about the document..."):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)
            
        # Generate AI response using the RAG chain
        with st.chat_message("assistant"):
            with st.spinner("Searching document and thinking..."):
                try:
                    response = st.session_state.rag_chain.invoke({"input": user_query})
                    answer = response["answer"]
                    st.markdown(answer)
                    
                    # Save assistant response to history
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"An error occurred: {e}")