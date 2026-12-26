import re
from typing import Iterable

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
from youtube_transcript_api import TranscriptsDisabled, YouTubeTranscriptApi


PROMPT_TEMPLATE = """
You are a helpful assistant.
Answer ONLY from the provided transcript context.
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


def fetch_transcript(video_id: str, languages: Iterable[str] = ("en",)) -> str:
    """Fetch and flatten the YouTube transcript for a video ID."""
    lang_list = list(languages)
    try:
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            transcript_list = YouTubeTranscriptApi.get_transcript(
                video_id, languages=lang_list
            )
            return " ".join(chunk["text"] for chunk in transcript_list)

        # Support youtube-transcript-api >= 1.0.0
        api = YouTubeTranscriptApi()
        fetched = api.fetch(video_id, languages=lang_list)
        return " ".join(snippet.text for snippet in fetched)
    except TranscriptsDisabled as exc:
        raise RuntimeError(
            f"No captions/transcripts are available for video '{video_id}'."
        ) from exc


def build_vector_store(
    transcript: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    embedding_model: str = "models/gemini-embedding-001",
) -> FAISS:
    """Split transcript text into chunks and index them in a FAISS vector store."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.create_documents([transcript])
    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)
    return FAISS.from_documents(chunks, embeddings)


def format_docs(retrieved_docs) -> str:
    """Join retrieved document contents with blank lines."""
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


def build_rag_chain(
    vector_store: FAISS,
    k: int = 4,
    chat_model: str = "gemini-2.5-flash",
    temperature: float = 0.2,
) -> Runnable:
    """Build the LCEL RAG chain for answering questions from the transcript."""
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
