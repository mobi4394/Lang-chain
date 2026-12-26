import os
import re
import time
from typing import Any, Iterable

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


PROMPT_TEMPLATE = """
You are a helpful assistant.
Answer ONLY from the provided video metadata and transcript context.
If the context is insufficient, just say you don't know.

{context}
Question: {question}
""".strip()


def extract_video_id(url_or_id: str) -> str:
    """Extract a YouTube video ID from a full URL or return the raw ID."""
    value = url_or_id.strip()
    patterns = [
        r"(?:v=|/v/|youtu\.be/|/embed/|/shorts/)([A-Za-z0-9_-]{11})",
        r"^([A-Za-z0-9_-]{11})$",
    ]
    for pattern in patterns:
        match = re.search(pattern, value)
        if match:
            return match.group(1)
    raise ValueError(f"Could not extract a valid YouTube video ID from: {url_or_id}")


def get_youtube_client(api_key: str | None = None):
    """Build an official YouTube Data API v3 client using an API key."""
    key = api_key or os.getenv("YOUTUBE_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "YOUTUBE_API_KEY (or GOOGLE_API_KEY) is not set for YouTube Data API v3."
        )
    return build("youtube", "v3", developerKey=key)


def fetch_video_metadata(video_id: str, api_key: str | None = None) -> dict[str, Any]:
    """Fetch video title, channel, description, and caption tracks via YouTube Data API v3."""
    youtube = get_youtube_client(api_key)
    video_resp = (
        youtube.videos()
        .list(part="snippet", id=video_id)
        .execute()
    )
    items = video_resp.get("items", [])
    if not items:
        raise RuntimeError(f"Video '{video_id}' not found via YouTube Data API v3.")

    snippet = items[0]["snippet"]
    captions_resp = (
        youtube.captions()
        .list(part="snippet", videoId=video_id)
        .execute()
    )
    caption_tracks = [
        {
            "id": item["id"],
            "language": item["snippet"].get("language"),
            "name": item["snippet"].get("name"),
        }
        for item in captions_resp.get("items", [])
    ]
    return {
        "title": snippet.get("title", ""),
        "channel": snippet.get("channelTitle", ""),
        "description": snippet.get("description", ""),
        "caption_tracks": caption_tracks,
    }


def _strip_srt(srt_text: str) -> str:
    """Convert SRT subtitle text into plain space-separated text."""
    lines = []
    for line in srt_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.isdigit() or "-->" in stripped:
            continue
        lines.append(stripped)
    return " ".join(lines)


def fetch_transcript_via_oauth(
    caption_id: str,
    client_secrets_file: str = "client_secrets.json",
) -> str:
    """Download a caption track using OAuth 2.0 (required by YouTube Data API v3)."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    scopes = ["https://www.googleapis.com/auth/youtube.force-ssl"]
    flow = InstalledAppFlow.from_client_secrets_file(client_secrets_file, scopes)
    creds = flow.run_local_server(port=0)
    youtube = build("youtube", "v3", credentials=creds)
    raw = youtube.captions().download(id=caption_id, tfmt="srt").execute()
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    return _strip_srt(text)


def fetch_transcript(
    video_id: str,
    languages: Iterable[str] = ("en",),
    metadata: dict[str, Any] | None = None,
    client_secrets_file: str = "client_secrets.json",
) -> str:
    """Fetch transcript via YouTube Data API OAuth (if configured) or youtube-transcript-api."""
    lang_list = list(languages)

    if metadata and metadata.get("caption_tracks") and os.path.exists(client_secrets_file):
        tracks = metadata["caption_tracks"]
        chosen = next(
            (t for t in tracks if t.get("language") in lang_list),
            tracks[0],
        )
        try:
            return fetch_transcript_via_oauth(chosen["id"], client_secrets_file)
        except HttpError as exc:
            if exc.resp.status != 403:
                raise

    try:
        from youtube_transcript_api import (
            NoTranscriptFound,
            TranscriptsDisabled,
            YouTubeTranscriptApi,
        )
    except ImportError as exc:
        raise RuntimeError(
            "YouTube Data API v3 only allows captions().download() for videos you own "
            "via OAuth 2.0 (client_secrets.json). For public third-party videos, install "
            "youtube-transcript-api (`pip install youtube-transcript-api`)."
        ) from exc

    try:
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            transcript_list = YouTubeTranscriptApi.get_transcript(
                video_id, languages=lang_list
            )
            return " ".join(chunk["text"] for chunk in transcript_list)

        api = YouTubeTranscriptApi()
        try:
            fetched = api.fetch(video_id, languages=lang_list)
        except NoTranscriptFound:
            transcript_list = api.list(video_id)
            available = next(iter(transcript_list), None)
            if available is None:
                raise
            fetched = available.fetch()
        return " ".join(snippet.text for snippet in fetched)
    except TranscriptsDisabled as exc:
        raise RuntimeError(
            f"No captions/transcripts are available for video '{video_id}'."
        ) from exc


def build_video_document(metadata: dict[str, Any], transcript: str) -> str:
    """Combine YouTube Data API v3 metadata and transcript into one document."""
    return (
        f"Title: {metadata.get('title', '')}\n"
        f"Channel: {metadata.get('channel', '')}\n"
        f"Description: {metadata.get('description', '')}\n\n"
        f"Transcript:\n{transcript}"
    )


def build_vector_store(
    document_text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    embedding_model: str = "models/gemini-embedding-001",
    batch_size: int = 40,
) -> FAISS:
    """Split text into chunks and index them in a FAISS vector store with rate-limit handling."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.create_documents([document_text])
    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)

    vector_store: FAISS | None = None
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        for attempt in range(4):
            try:
                if vector_store is None:
                    vector_store = FAISS.from_documents(batch, embeddings)
                else:
                    vector_store.add_documents(batch)
                break
            except Exception as exc:
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    wait_seconds = 62
                    print(
                        f"Embedding rate limit hit (chunk {i + 1}/{len(chunks)}). "
                        f"Waiting {wait_seconds}s before retrying..."
                    )
                    time.sleep(wait_seconds)
                else:
                    raise
        else:
            raise RuntimeError("Exceeded retry attempts due to embedding rate limits.")

    assert vector_store is not None
    return vector_store


def format_docs(retrieved_docs) -> str:
    """Join retrieved document contents with blank lines."""
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


def build_rag_chain(
    vector_store: FAISS,
    k: int = 4,
    chat_model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.2,
) -> Runnable:
    """Build the LCEL RAG chain for answering questions from the video."""
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )
    llm = ChatGoogleGenerativeAI(model=chat_model, temperature=temperature)
    parser = StrOutputParser()

    parallel_chain = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
    )
    return parallel_chain | prompt | llm | parser
