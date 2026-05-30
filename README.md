# AI Shopping Agent Server

A lightweight FastAPI backend for a children\'s bookstore assistant.

The server provides:
- A chat endpoint powered by OpenAI chat completions.
- A semantic product search endpoint powered by OpenAI embeddings.

## Tech Stack

- Python
- FastAPI
- OpenAI Python SDK
- Pydantic
- python-dotenv
- httpx

## Project Structure

- `main.py`: API routes, prompt construction, chat flow, and embedding-based product search.

## API Endpoints

### `POST /chat`

Generates a conversational assistant reply based on:
- User message
- Conversation history
- Available products

Expected request body (example):

```json
{
  "message": "Do you have books for a 6-year-old?",
  "history": [
    { "role": "user", "content": "Hi" },
    { "role": "assistant", "content": "Hello!" }
  ],
  "products": [
    {
      "id": "b1",
      "title": "The Brave Fox",
      "summary": "A story about courage and friendship."
    }
  ]
}
```

Response (example):

```json
{
  "reply": "..."
}
```

### `POST /search`

Performs semantic matching between a free-text query and provided products.
Returns products sorted by similarity score (highest first), filtered by an internal relevance threshold.

Expected request body (example):

```json
{
  "query": "adventure stories for early readers",
  "products": [
    {
      "id": "b1",
      "title": "The Brave Fox",
      "summary": "A story about courage and friendship.",
      "price": 12.99,
      "imageUrl": "https://...",
      "authorName": "Jane Doe"
    }
  ]
}
```

## Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
STORE_NAME=Your Store Name
STORE_DESCRIPTION=Short store description here
```

## Local Development

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install fastapi uvicorn openai python-dotenv httpx pydantic
```

3. Run the server:

```bash
uvicorn main:app --reload --port 8001
```

4. Open interactive docs:

- Swagger UI: `http://127.0.0.1:8001/docs`
- ReDoc: `http://127.0.0.1:8001/redoc`

## Notes

- The code currently creates an HTTP client with SSL verification disabled (`verify=False`).
- For production, enable SSL verification and lock down CORS origins.
