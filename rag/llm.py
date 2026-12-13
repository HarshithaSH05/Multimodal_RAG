import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError

load_dotenv()


def generate_response(query, context=None, mode="answer", history=None):
    if not context or not context.strip():
        return "I couldn't find supporting passages in the selected documents. Try a more specific question or add another source."

    mode_instructions = {
        "answer": "Answer clearly and directly. Use short paragraphs or bullets where helpful.",
        "brief": "Create a concise executive briefing with a one-sentence takeaway, key points, and any caveats supported by the evidence.",
        "study": "Teach the material simply. Explain key ideas, then finish with three short recall questions and their answers.",
        "compare": "Compare the supplied sources. Separate shared points, meaningful differences, and details unique to each source.",
    }
    history_text = ""
    if history:
        history_text = "\nRecent conversation:\n" + "\n".join(
            f"{message['role'].title()}: {message['content']}" for message in history[-6:]
        )

    prompt = f"""You are InsightForge, an evidence-first document research assistant.
Answer using ONLY the source excerpts below. Never invent facts or rely on outside knowledge.
Use the source labels exactly as given for inline citations, for example [filename · passage 2].
If the evidence does not answer the question, say so plainly and identify what is missing.
Task: {mode_instructions.get(mode, mode_instructions['answer'])}
{history_text}

Source excerpts:
{context}

User request:
{query}

Response:"""

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to your environment to enable AI responses.")

    client = genai.Client(api_key=api_key)
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
            )
            break
        except APIError as error:
            status_code = getattr(error, "code", None)
            retryable = status_code in {500, 502, 503, 504}
            if not retryable:
                raise
            if attempt == 2:
                if status_code == 503:
                    raise RuntimeError(
                        "Gemini is temporarily overloaded. Please wait a moment and try again."
                    ) from error
                raise
            time.sleep(1.5 * (2 ** attempt))

    return (response.text or "I couldn't generate a response for that request.").strip()
