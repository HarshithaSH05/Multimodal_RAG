from google import genai

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def generate_response(query, context=None):
    if not context or not context.strip():
        return "The answer is not present in the uploaded file."

    prompt = f"""You are a strict document assistant. Answer the user's question using ONLY the context provided below.
- Extract the exact facts accurately from the context.
- Do NOT use outside knowledge or guess anything not in the context.
- If the answer cannot be found in the context, reply exactly with: "The answer is not present in the uploaded file."

Context:
{context}

Question:
{query}

Answer:"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text.strip()