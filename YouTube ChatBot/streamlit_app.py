import os

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import (
    build_rag_chain,
    build_vector_store,
    build_video_document,
    extract_video_id,
    fetch_transcript,
    fetch_video_metadata,
)

load_dotenv()

if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

st.set_page_config(
    page_title="YouTube ChatBot",
    page_icon=":material/smart_display:",
    layout="wide",
)


@st.cache_resource(show_spinner=False, max_entries=5)
def load_video_rag(video_id: str) -> dict:
    """Fetch metadata, transcript, and build the FAISS RAG chain for a video."""
    metadata = fetch_video_metadata(video_id)
    transcript = fetch_transcript(video_id, metadata=metadata)
    document_text = build_video_document(metadata, transcript)
    vector_store = build_vector_store(document_text)
    chain = build_rag_chain(vector_store)
    return {
        "video_id": video_id,
        "metadata": metadata,
        "transcript": transcript,
        "chain": chain,
    }


if "active_video" not in st.session_state:
    st.session_state.active_video = None
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title(":material/smart_display: YouTube ChatBot")
st.caption("Ask questions about any YouTube video using YouTube Data API v3, FAISS, and Gemini.")

if not os.getenv("GOOGLE_API_KEY"):
    st.error(
        "Missing `GOOGLE_API_KEY`. Add it to your `.env` file and restart the app.",
        icon=":material/error:",
    )
    st.stop()

with st.sidebar:
    st.subheader("Load a video")
    with st.form("load_video_form"):
        url_or_id = st.text_input(
            "YouTube URL or video ID",
            placeholder="https://www.youtube.com/watch?v=...",
        )
        submitted = st.form_submit_button(
            "Load video",
            type="primary",
            icon=":material/download:",
            width="stretch",
        )

    if submitted:
        if not url_or_id.strip():
            st.warning("Please enter a YouTube URL or video ID.")
        else:
            try:
                vid = extract_video_id(url_or_id)
                with st.status("Processing video...", expanded=True) as status:
                    st.write("Fetching metadata, transcript, and building FAISS index...")
                    rag_data = load_video_rag(vid)
                    status.update(label="Video ready!", state="complete", expanded=False)
                st.session_state.active_video = rag_data
                st.session_state.messages = []
            except Exception as exc:
                st.error(f"Failed to load video: {exc}", icon=":material/error:")

    active = st.session_state.active_video
    if active:
        st.divider()
        meta = active["metadata"]
        st.video(f"https://www.youtube.com/watch?v={active['video_id']}")
        st.markdown(f"**{meta['title']}**")
        st.caption(f"Channel: {meta['channel']}")

        if st.button(
            "Clear chat",
            icon=":material/delete:",
            width="stretch",
        ):
            st.session_state.messages = []
            st.rerun()

        with st.expander("Transcript preview"):
            preview = active["transcript"][:2000]
            if len(active["transcript"]) > 2000:
                preview += "..."
            st.text(preview)

active = st.session_state.active_video
if not active:
    st.info(
        "Paste a YouTube URL or video ID in the sidebar and click **Load video** to start chatting.",
        icon=":material/arrow_back:",
    )
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about this video..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking..."):
                    answer = active["chain"].invoke(prompt)
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as exc:
                st.error(f"Error generating answer: {exc}", icon=":material/error:")
