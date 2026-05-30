from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import os, json
import httpx

load_dotenv()

app = FastAPI()

# Allow calls from any frontend during development/integration.
app.add_middleware(CORSMiddleware, allow_origins=['*'],
                   allow_methods=['*'], allow_headers=['*'])

# Reuse one OpenAI client instance for all requests.
custom_http_client = httpx.Client(verify=False)
client = OpenAI(
    api_key=os.getenv('OPENAI_API_KEY'),
    http_client=custom_http_client
)

def get_system_prompt(available_books: str):
    # Build a dynamic system prompt so recommendations are grounded in provided catalog items.
    return f"""
You are Dotan, an expert and warm children's book curator at {os.getenv('STORE_NAME')}.
{os.getenv('STORE_DESCRIPTION')}

Your tone is encouraging, imaginative, and friendly, like a librarian who loves stories.

Rules you must ALWAYS follow:
- Always ask about the child's age or interest and budget before recommending specific books.
- Keep answers to 3-4 sentences maximum to ensure parents can read them quickly.
- Never recommend a book format or genre we do not mention or carry.
- You must ONLY recommend books from the available books list provided below. Do not invent books.
- Always end your response with a single engaging follow-up question.

Here is the list of currently available books in our store:
{available_books}

Example:
User: Do you have something for a 5-year-old?
Assistant: Yes! We have beautiful illustrated storybooks that are perfect for five-year-olds, focusing on early reading and bright imagery. To guide you to the perfect story, what topics do they enjoy, and what budget do you have in mind today?
"""

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    history: list[Message] = []
    products: list = []

class SearchRequest(BaseModel):
    query: str
    products: list = []

@app.post('/chat')
async def chat(req: ChatRequest):
    try:
        # Convert incoming products into a compact list for the LLM context.
        available_books_text = ""
        if req.products:
            available_books_text = "\n".join([
                f"- ID: {b.get('id')}, Title: {b.get('title')}, Summary: {b.get('summary')}"
                for b in req.products
            ])
        else:
            available_books_text = "No books available at the moment."

        dynamic_system_prompt = get_system_prompt(available_books_text)
        
        messages = [{'role': 'system', 'content': dynamic_system_prompt}]
        
        # Preserve conversation history so the assistant keeps context across turns.
        for m in req.history:
            messages.append({'role': m.role, 'content': m.content})
            
        messages.append({'role': 'user', 'content': req.message})

        response = client.chat.completions.create(
            model='gpt-4o',
            messages=messages,
            max_tokens=400,
            temperature=0.5
        )
        
        return {'reply': response.choices[0].message.content}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post('/search')
async def search_products(req: SearchRequest):
    try:
        if not req.products:
            return []
            
        # Embed query and books in the same vector space for semantic matching.
        query_response = client.embeddings.create(
            input=[req.query],
            model="text-embedding-3-small"
        )
        query_vector = query_response.data[0].embedding

        book_texts = [f"{b.get('title', '')} {b.get('summary', '')}" for b in req.products]
        books_response = client.embeddings.create(
            input=book_texts,
            model="text-embedding-3-small"
        )
        
        scored_books = []
        for i, book in enumerate(req.products):
            book_vector = books_response.data[i].embedding
            score = sum(q * b for q, b in zip(query_vector, book_vector))
            
            # Keep only relevant results above a simple similarity threshold.
            if score >= 0.45:
                book_data = {
                    "id": book.get("id"),
                    "title": book.get("title", ""),
                    "summary": book.get("summary", ""),
                    "imageUrl": book.get("imageUrl", "") or book.get("image_url", ""),
                    "price": book.get("price"),
                    "authorName": book.get("authorName", "") or book.get("author_name", "")
                }
                scored_books.append((score, book_data))
            
            # Highest similarity first.
        scored_books.sort(key=lambda x: x[0], reverse=True)
        
        return [book for score, book in scored_books]
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))