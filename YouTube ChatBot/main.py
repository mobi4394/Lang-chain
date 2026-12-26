import os
import sys

from dotenv import load_dotenv

from rag_pipeline import (
    build_rag_chain,
    build_vector_store,
    extract_video_id,
    fetch_transcript,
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

    url_or_id = input("Enter a YouTube URL or video ID: ").strip()
    if not url_or_id:
        print("Error: No YouTube URL or video ID provided.")
        return 1

    try:
        video_id = extract_video_id(url_or_id)
        print(f"Fetching transcript for video ID: {video_id}...")
        transcript = fetch_transcript(video_id)
        print("Building FAISS vector store...")
        vector_store = build_vector_store(transcript)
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
