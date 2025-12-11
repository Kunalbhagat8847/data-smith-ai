import streamlit as st
import os
import tempfile
from typing import List, Union, TypedDict
import io
import openai

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END

import PyPDF2
from PIL import Image
from pytesseract import pytesseract, Output
from youtube_transcript_api import YouTubeTranscriptApi
import fitz 


class AgentState(TypedDict):
    messages: List[Union[SystemMessage, HumanMessage, AIMessage]]
    context_text: str     
    rag_ready: bool      
    next_step: str
    final_response: str

def process_file_to_chroma(file_obj, file_type):
    text = ""
    ocr_confidence = None
    try:
        if file_type == "pdf":
            raw = file_obj.read()
            text = ""
            try:
                reader = PyPDF2.PdfReader(io.BytesIO(raw))
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            except Exception:
                text = ""
            if not text.strip():
                doc = fitz.open(stream=raw, filetype="pdf")
                all_confidences = []
                for page in doc:
                    pix = page.get_pixmap()
                    image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    data = pytesseract.image_to_data(image, output_type=Output.DICT)
                    words = [w for w in data['text'] if w.strip()]
                    if words:
                        text += " ".join(words) + "\n"
                    page_confs = [int(c) for c in data['conf'] if c != '-1']
                    all_confidences.extend(page_confs)
                if all_confidences:
                    ocr_confidence = sum(all_confidences) / len(all_confidences)
        elif file_type == "image":
            image = Image.open(file_obj).convert("RGB")
            data = pytesseract.image_to_data(image, output_type=Output.DICT)
            words = [w for w in data['text'] if w.strip()]
            text = " ".join(words)
            confs = [int(c) for c in data['conf'] if c != '-1']
            if confs:
                ocr_confidence = sum(confs) / len(confs)
        elif file_type == "audio":
            openai.api_key = st.session_state["openai_api_key"]
            suffix = os.path.splitext(file_obj.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file_obj.read())
                tmp.flush()
                tmp.seek(0)
                try:
                    transcription = openai.Audio.transcribe("whisper-1", open(tmp.name, "rb"))
                    text = transcription.get("text", "")
                except Exception as e:
                    text = f"[Error transcribing audio: {e}]"
                finally:
                    tmp.close()
                    os.remove(tmp.name)
        elif file_type == "text":
            text = file_obj.read().decode("utf-8")
        elif file_type == "youtube":
            try:
                video_id = file_obj.split("v=")[1].split("&")[0]
                transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
                text = " ".join(entry['text'] for entry in transcript_list)
            except Exception as e:
                text = f"[YouTube transcript not available: {e}]"
        else:
            return "Unsupported file type.", False, None
    except Exception as e:
        return f"Error processing file: {e}", False, None

    if not text.strip():
        return "No text extracted.", False, ocr_confidence

    st.session_state["extracted_text"] = text

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = splitter.split_text(text)
    embeddings = OpenAIEmbeddings(openai_api_key=st.session_state["openai_api_key"])
    vectorstore = Chroma.from_texts(texts=splits, embedding=embeddings, collection_name="user_docs")
    st.session_state["vectorstore"] = vectorstore

    return text, True, ocr_confidence

def node_intent_router(state: AgentState):
    llm = get_llm()
    if not llm:
        return {"next_step": "CHAT"}
    system_prompt = """
You are an orchestrator. Determine the user's intent from their query:

- Reply "SUMMARIZER" if the user wants a summary of the uploaded content.
- Reply "SENTIMENT" for sentiment analysis.
- Reply "CODER" for code explanation/debugging.
- Reply "RAG_QA" for questions about the uploaded document.
- Reply "CHAT" for general Q&A not related to the file.
- Reply "ASK_CLARIFICATION" if it is unclear what to do (never guess).

Output ONLY the worker name.
"""
    context_flag = "True" if state.get("context_text") else "False"
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("system", f"Context available: {context_flag}"),
        ("user", "{input}")
    ])
    user_msg = state["messages"][-1].content
    res = (prompt_template | llm).invoke({"input": user_msg})
    intent = res.content.strip().upper()
    if intent not in ["SUMMARIZER","SENTIMENT","CODER","RAG_QA","CHAT","ASK_CLARIFICATION"]:
        intent = "ASK_CLARIFICATION"
    return {"next_step": intent}

def node_clarifier(state: AgentState):
    """Ask the user what to do next if the intent is unclear."""
    return {"final_response": "Content is loaded. What would you like me to do with it? (e.g., summarize, analyze sentiment, explain code)"}

def node_summarizer(state: AgentState):
    llm = get_llm()
    context = state["context_text"]
    prompt = (
        f"Summarize the following text:\n\n{context[:10000]}\n\n"
        "Format your answer as:\n"
        "1. **One-line summary**: ...\n"
        "2. **Key Points**:\n"
        "- ...\n"
        "- ...\n"
        "- ...\n"
        "3. **Detailed Summary**: (5 sentences)"
    )
    res = llm.invoke(prompt)
    return {"final_response": res.content}

def node_sentiment(state: AgentState):
    llm = get_llm()
    context = state["context_text"]
    prompt = (
        "Analyze the sentiment of the following text.\n"
        "Output format:\n"
        "- **Label**: [POSITIVE/NEGATIVE/NEUTRAL]\n"
        "- **Confidence**: [0-100%]\n"
        "- **Justification**: [One-sentence explanation]\n\n"
        f"Text:\n{context[:5000]}"
    )
    res = llm.invoke(prompt)
    return {"final_response": res.content}

def node_coder(state: AgentState):
    llm = get_llm()
    context = state["context_text"]
    query = state["messages"][-1].content
    prompt = (
        f"User query: {query}\n"
        f"Code context:\n{context[:5000]}\n"
        "Explain what this code does, identify any bugs or issues, and mention its time complexity."
    )
    res = llm.invoke(prompt)
    return {"final_response": res.content}

def node_rag_qa(state: AgentState):
    llm = get_llm()
    query = state["messages"][-1].content
    if st.session_state.get("vectorstore"):
        retriever = st.session_state["vectorstore"].as_retriever()
        docs = retriever.invoke(query)
        context = "\n".join(d.page_content for d in docs)
    else:
        context = state["context_text"]
    prompt = (
        "Answer the question using ONLY the provided context.\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}"
    )
    res = llm.invoke(prompt)
    return {"final_response": res.content}

def node_chat(state: AgentState):
    llm = get_llm()
    if not llm:
        return {"final_response": "Hello! How can I assist you today?"}
    messages = state["messages"]
    res = llm.invoke(messages)
    return {"final_response": res.content}

def get_llm():
    if not st.session_state.get("openai_api_key"):
        return None
    return ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=st.session_state["openai_api_key"])

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("router", node_intent_router)
    graph.add_node("summarizer", node_summarizer)
    graph.add_node("sentiment", node_sentiment)
    graph.add_node("coder", node_coder)
    graph.add_node("rag_qa", node_rag_qa)
    graph.add_node("chat", node_chat)
    graph.add_node("clarifier", node_clarifier)
    graph.set_entry_point("router")
    graph.add_conditional_edges(
        "router",
        lambda state: state["next_step"].lower(),
        {
            "summarizer": "summarizer",
            "sentiment": "sentiment",
            "coder": "coder",
            "rag_qa": "rag_qa",
            "chat": "chat",
            "ask_clarification": "clarifier"
        }
    )
    for node in ["summarizer","sentiment","coder","rag_qa","chat","clarifier"]:
        graph.add_edge(node, END)
    return graph.compile()

def main():
    st.set_page_config(page_title="Agentic RAG Graph", layout="wide")
    st.title("LangGraph Multi-Agent RAG System")

    with st.sidebar:
        st.header("Configuration")
        api_key = st.text_input("OpenAI API Key", type="password")
        if api_key:
            st.session_state["openai_api_key"] = api_key
            openai.api_key = api_key
        st.divider()
        st.header("Data Source")
        upload_mode = st.radio("Input Type", ["None", "PDF", "Image", "Audio", "YouTube URL"])
        uploaded_file = None
        youtube_url = None
        if upload_mode in ["PDF", "Image", "Audio"]:
            ext_map = {"PDF": ["pdf"], "Image": ["png","jpg","jpeg"], "Audio": ["wav","mp3","m4a"]}
            uploaded_file = st.file_uploader(f"Upload {upload_mode}", type=ext_map[upload_mode])
        elif upload_mode == "YouTube URL":
            youtube_url = st.text_input("YouTube video URL")
        process_btn = st.button("Process & Index Data")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if process_btn:
        if not st.session_state.get("openai_api_key"):
            st.error("Please provide an API Key first.")
        else:
            with st.spinner("Extracting content & indexing..."):
                if uploaded_file:
                    extracted_text, is_rag_ready, ocr_conf = process_file_to_chroma(uploaded_file, upload_mode.lower())
                elif youtube_url:
                    extracted_text, is_rag_ready, ocr_conf = process_file_to_chroma(youtube_url, "youtube")
                else:
                    extracted_text, is_rag_ready, ocr_conf = "", False, None

                st.session_state["current_context"] = extracted_text
                st.session_state["rag_ready"] = is_rag_ready

                if extracted_text:
                    st.success("Content processed successfully!")
                else:
                    st.warning("No content was extracted.")

                if extracted_text:
                    st.subheader("Extracted Text")
                    display_text = extracted_text[:10000] + ("..." if len(extracted_text) > 10000 else "")
                    st.write(display_text)
                    if ocr_conf is not None:
                        st.write(f"OCR Confidence: {ocr_conf:.1f}%")

                st.session_state["messages"].append({
                    "role": "system", 
                    "content": f"Content loaded. Length: {len(extracted_text)} characters."
                })

    for msg in st.session_state["messages"]:
        if msg["role"] != "system":
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    if prompt := st.chat_input("Ask me something or give a command..."):
        if not st.session_state.get("openai_api_key"):
            st.error("API Key required.")
            st.stop()

        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)


        context_text = st.session_state.get("current_context", "")
        rag_ready = st.session_state.get("rag_ready", False)
        lc_messages = []
        for m in st.session_state["messages"]:
            if m["role"] == "user":
                lc_messages.append(HumanMessage(content=m["content"]))
            elif m["role"] == "assistant":
                lc_messages.append(AIMessage(content=m["content"]))

        initial_state = {
            "messages": lc_messages,
            "context_text": context_text,
            "rag_ready": rag_ready,
            "next_step": "",
            "final_response": ""
        }

        graph_app = build_graph()
        with st.spinner("Agent is thinking..."):
            final_state = graph_app.invoke(initial_state)
            response_text = final_state["final_response"]

        st.session_state["messages"].append({"role": "assistant", "content": response_text})
        with st.chat_message("assistant"):
            st.markdown(response_text)

if __name__ == "__main__":
    main()