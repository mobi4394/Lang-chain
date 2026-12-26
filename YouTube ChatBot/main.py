import os
import sys

from dotenv import load_dotenv

from rag_pipeline import (
    build_rag_chain,
    build_vector_store,
    build_video_document,
    extract_video_id,
    fetch_transcript,
    fetch_video_metadata,
)


def main() -> int:
    load_dotenv()

    if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

    if not os.getenv("GOOGLE_API_KEY"):
        print(
            "Error: GOOGLE_API_KEY is not set. "
            "Create a .env file from .env.example or set the environment variable."
        )
        return 1

    if not os.getenv("YOUTUBE_API_KEY"):
        print(
            "Note: YOUTUBE_API_KEY is not set; falling back to GOOGLE_API_KEY "
            "for YouTube Data API v3."
        )

    url_or_id = input("Enter a YouTube URL or video ID: ").strip()
    if not url_or_id:
        print("Error: No YouTube URL or video ID provided.")
        return 1

    try:
        video_id = extract_video_id(url_or_id)
        print(f"Fetching video metadata via YouTube Data API v3 for: {video_id}...")
        metadata = fetch_video_metadata(video_id)
        print(f"Title: {metadata['title']} ({metadata['channel']})")
        print("Fetching transcript...")
        transcript = fetch_transcript(video_id, metadata=metadata)
        document_text = build_video_document(metadata, transcript)
        print("Building FAISS vector store...")
        vector_store = build_vector_store(document_text)
        chain = build_rag_chain(vector_store)
    except Exception as exc:
        print(f"Setup failed: {exc}")
        return 1

    print("\nReady! Ask questions about the video (type 'exit' or 'quit' to stop).\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        try:
            answer = chain.invoke(question)
            print(f"\nAssistant: {answer}\n")
        except Exception as exc:
            print(f"\nError generating answer: {exc}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
