import os
import json
from typing import List, Optional
from collections import defaultdict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions

load_dotenv()

# === NVIDIA OpenAI-compatible client ===
client = OpenAI(
    base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
    api_key=os.environ.get("NVIDIA_API_KEY"),
)
CHAT_MODEL = os.getenv("NVIDIA_MODEL", "openai/gpt-oss-120b")
EMBED_MODEL = os.getenv("NVIDIA_EMBED_MODEL", "nvidia/nv-embed-v1")

# === ChromaDB local persistent store ===
CHROMA_DIR = os.getenv("CHROMA_DIR", os.path.join(os.getcwd(), "chroma_store"))
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)

collection = chroma_client.get_or_create_collection(
    name="scholarships",
    metadata={"description": "Chunks from scholarship.txt for RAG"},
)

# Use OpenAI-compat embedding function via NVIDIA API
# We'll call embeddings ourselves to control model

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Get embeddings from NVIDIA embeddings endpoint."""
    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
    )
    # OpenAI embeddings response returns data list with embedding vectors
    return [item.embedding for item in resp.data]

# === FastAPI app ===
app = FastAPI(title="YojanaAI Scholarship Bot", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Conversation history storage (in-memory; use persistent DB in production)
conversation_history: dict[str, list[dict]] = defaultdict(list)

# === Models ===
class StudentProfile(BaseModel):
    class_level: Optional[str] = None  # e.g., "9-12", "graduation", "post-grad"
    category: Optional[str] = None      # "General", "OBC", "SC", "ST"
    family_income: Optional[int] = None # Annual in rupees
    gender: Optional[str] = None        # "Male", "Female", "Other"
    domicile: Optional[str] = "Chhattisgarh"

class ChatRequest(BaseModel):
    message: str
    student_profile: Optional[StudentProfile] = None

class ConversationRequest(BaseModel):
    session_id: str
    message: str
    student_profile: Optional[StudentProfile] = None

class EligibilityCheckRequest(BaseModel):
    """Request for scheme eligibility based on student profile"""
    class_level: str
    category: str
    family_income: Optional[int] = None
    gender: Optional[str] = None

class ApplicationGuideRequest(BaseModel):
    """Request for application guide for a specific scheme"""
    scheme_name: str
    student_profile: StudentProfile

# === Utilities ===

SCHOLARSHIP_TXT = os.path.join(os.getcwd(), "scholarship.txt")

def chunk_text(text: str, max_chars: int = 1500) -> List[str]:
    """Chunk text by max_chars, preserving meaningful breaks."""
    if not text or not text.strip():
        return []
    
    chunks = []
    lines = text.splitlines()
    
    buf = []
    size = 0
    for ln in lines:
        ln = ln.rstrip()  # Keep leading whitespace for formatting
        ln_len = len(ln)
        
        # If adding this line would exceed max_chars, flush buffer
        if buf and size + ln_len + 1 > max_chars:
            chunk = "\n".join(buf)
            if chunk.strip():  # Only add non-empty chunks
                chunks.append(chunk)
            buf = [ln]
            size = ln_len
        else:
            buf.append(ln)
            size += ln_len + 1
    
    # Final buffer
    if buf:
        chunk = "\n".join(buf)
        if chunk.strip():
            chunks.append(chunk)
    
    return chunks

def ensure_index_populated():
    """Populate ChromaDB index from scholarship.txt on first run."""
    if not os.path.exists(SCHOLARSHIP_TXT):
        print(f"Warning: {SCHOLARSHIP_TXT} not found. Skipping index population.")
        return
    
    count = collection.count()
    if count > 0:
        print(f"✓ Index already populated with {count} chunks.")
        return
    
    try:
        print(f"Reading {SCHOLARSHIP_TXT}...")
        with open(SCHOLARSHIP_TXT, "r", encoding="utf-8") as f:
            text = f.read()
        
        print(f"Text size: {len(text)} chars")
        chunks = chunk_text(text)
        print(f"Generated {len(chunks)} chunks")
        
        if not chunks:
            print("Warning: No chunks generated from scholarship.txt")
            return
        
        print(f"Generating embeddings for {len(chunks)} chunks...")
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        embeddings = embed_texts(chunks)
        
        print(f"Adding to ChromaDB...")
        collection.add(ids=ids, documents=chunks, embeddings=embeddings)
        print(f"✓ Successfully indexed {len(chunks)} chunks in ChromaDB.")
    except Exception as e:
        print(f"✗ Error populating index: {e}")
        import traceback
        traceback.print_exc()
        print("Continuing without pre-indexed data.")

ensure_index_populated()

@app.get("/info")
def info():
    return {"status": "ok", "model": CHAT_MODEL, "embeddings": EMBED_MODEL, "chunks": collection.count()}

@app.get("/")
def chat_page():
    """Serve the chat interface at root."""
    return FileResponse("chat.html", media_type="text/html")

@app.post("/llm/chat")
def llm_chat(req: ChatRequest):
    context = None
    # Retrieve top context via embeddings if query provided
    q = req.message
    try:
        q_emb = embed_texts([q])[0]
        results = collection.query(query_embeddings=[q_emb], n_results=5)
        docs = results.get("documents", [[]])[0]
        context = "\n\n".join(docs)
    except Exception:
        context = None

    prompt = (
        "You are a helpful scholarship assistant for Chhattisgarh students.\n"
        "Answer using the context when available; cite portals and steps clearly.\n\n"
    )
    if req.student_profile:
        prompt += f"Student Profile: {req.student_profile.model_dump()}\n\n"
    if context:
        prompt += f"Context:\n{context}\n\n"
    prompt += f"Question: {req.message}\n"

    completion = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": "Provide concise, accurate guidance."},
                  {"role": "user", "content": prompt}],
        temperature=0.2,
        top_p=1.0,
        # Let the model answer fully (no explicit token cap)
    )
    return {"answer": completion.choices[0].message.content}

@app.post("/api/chat")
def conversation_chat(req: ConversationRequest):
    """
    Main chat endpoint with conversation history and grounded responses.
    Maintains context across messages and prevents hallucination.
    """
    session_id = req.session_id
    user_message = req.message.strip()

    if not user_message:
        raise HTTPException(status_code=400, detail="Empty message")

    # Retrieve top-k relevant chunks via RAG
    try:
        q_emb = embed_texts([user_message])[0]
        results = collection.query(query_embeddings=[q_emb], n_results=7)
        context_chunks = results.get("documents", [[]])[0]
        context = "\n\n".join(context_chunks) if context_chunks else ""
    except Exception as e:
        print(f"Error retrieving context: {e}")
        context = ""

    # Build conversation history for context
    history = conversation_history.get(session_id, [])

    # Strict system prompt to prevent hallucination
    system_prompt = """You are YojanaAI, a specialized Chhattisgarh scholarship assistant.

## CRITICAL RULES:
1. **ONLY provide information from the given context.** Do not invent scholarships, policies, amounts, or requirements.
2. **If you don't know, say so explicitly.** Use phrases like "Based on the available information..." or "I don't have details on..."
3. **Always cite sources** - mention which scheme, department, or portal the info comes from.
4. **Include official links** when relevant (e.g., https://schoolscholarship.cg.nic.in, https://postmatric-scholarship.cg.nic.in).
5. **Be specific about deadlines, amounts, and eligibility.** Never guess or extrapolate.
6. **Acknowledge limitations** - some schemes may have updated details on official portals.
7. **KEEP RESPONSES SHORT AND FOCUSED** - maximum 250 words. NO TABLES.

## RESPONSE FORMAT:
Use simple bullet points, not tables. For lists, use numbered or dashed bullets.
Example format:
- **Scheme Name** (Category eligible)
  - Income limit: ₹X lakh
  - Key docs: Aadhaar, certificates
  - Portal: [link]

## YOUR ROLE:
- Help students understand eligibility criteria
- Guide on required documents
- Explain application processes
- Provide links to official portals
- Clarify income limits and categories
- Answer FAQ-style questions

## TONE:
- Friendly, professional, **very concise**
- Use bullet points for clarity
- Bold important details using **text**
- For comprehensive lists, suggest: "I can explain each scheme separately. Which interests you?"
- Use action-oriented language

## IMPORTANT:
- If a question is outside scholarship/education scope, politely redirect to official channels.
- If you're uncertain about details, explicitly state the limitation and suggest checking official sources.
- **Never use tables.** Use simple bulleted lists only.
- If the answer would be long, ask the student to narrow down the question."""

    # Build messages for LLM
    messages = [
        {"role": "system", "content": system_prompt}
    ]

    # Add conversation history (last 5 exchanges to keep context window manageable)
    for msg in history[-10:]:  # Keep last 10 messages (5 rounds)
        messages.append(msg)

    # Add current context and question
    context_message = f"**Relevant Information from Official Chhattisgarh Scholarship Guide:**\n\n{context}" if context else "**Note:** Limited context available. Please refer to official portals for complete information."
    
    # Add student profile if available
    profile_context = ""
    if req.student_profile:
        p = req.student_profile
        profile_context = f"\n\n**Student Profile:** Level: {p.class_level or 'N/A'}, Category: {p.category or 'N/A'}, Income: ₹{p.family_income or 'N/A'}"
    
    messages.append({
        "role": "user",
        "content": f"{context_message}{profile_context}\n\n**Student Question:** {user_message}"
    })

    # Call NVIDIA LLM
    try:
        completion = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            temperature=0.05,  # Even lower - more strict adherence to prompt
            top_p=0.9,
            # No explicit max_tokens to allow full responses
            timeout=60
        )
        answer = completion.choices[0].message.content
    except Exception as e:
        print(f"Error calling LLM: {e}")
        answer = f"⚠️ Error generating response: {str(e)}. Please try again or visit official portals directly."

    # Store in conversation history
    conversation_history[session_id].append({"role": "user", "content": user_message})
    conversation_history[session_id].append({"role": "assistant", "content": answer})

    # Clean up old sessions (> 1 hour old, using simple heuristic)
    # In production, use timestamps and proper cleanup
    if len(conversation_history) > 100:
        oldest_key = min(conversation_history.keys(), key=lambda x: int(x.split('_')[1]) if '_' in x else 0)
        del conversation_history[oldest_key]

    return {"answer": answer}

class RAGQuery(BaseModel):
    query: str
    top_k: int = 5

@app.post("/wizard/check-eligibility")
def check_eligibility(req: EligibilityCheckRequest):
    """
    Check which scholarships a student is eligible for based on profile.
    Returns list of eligible schemes with brief details.
    """
    print(f"\n=== ELIGIBILITY CHECK v2 ===")
    print(f"Profile: {req.class_level}, {req.category}, ₹{req.family_income}")
    
    # Build search query
    profile_query = f"scholarships eligibility {req.category} {req.class_level}"
    
    # Get context from RAG
    context = ""
    try:
        q_emb = embed_texts([profile_query])[0]
        results = collection.query(query_embeddings=[q_emb], n_results=8)
        docs = results.get("documents", [[]])[0]
        context = "\n\n".join(docs) if docs else ""
        print(f"Retrieved {len(docs)} documents")
    except Exception as e:
        print(f"RAG error: {e}")
        context = ""

    # Simpler, more direct prompt
    prompt = f"""Based on the scholarship information below, list scholarships for this student:

STUDENT:
- Education Level: {req.class_level}
- Category: {req.category}
- Family Income: ₹{req.family_income if req.family_income else 'Not specified'}/year

SCHOLARSHIP DATABASE:
{context if context else 'No specific data available. Use general knowledge of Chhattisgarh scholarships.'}

TASK: List 3-5 scholarships this student can apply for. For each:
- **Name**: Scheme name
- **Amount**: Annual amount if known
- **Key requirement**: Main eligibility point

Use bullet points. Be brief (under 200 words). Do NOT use tables."""

    # Call LLM with retry + guaranteed non-null response
    def call_llm(messages, max_tokens=600, temperature=0.1):
        try:
            return client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages,
                temperature=temperature,
                top_p=0.9,
                max_tokens=max_tokens,
                timeout=60,
            )
        except Exception as e:
            print(f"LLM Error: {type(e).__name__}: {e}")
            return None

    print("Calling NVIDIA LLM (attempt 1)...")
    messages = [
        {"role": "system", "content": "You are a helpful scholarship advisor for Chhattisgarh. Return concise bullet points only. NO TABLES."},
        {"role": "user", "content": prompt},
    ]
    completion = call_llm(messages)

    eligible_schemes = None
    if completion and completion.choices and completion.choices[0].message and completion.choices[0].message.content:
        eligible_schemes = completion.choices[0].message.content
        print(f"LLM Response received: {len(eligible_schemes)} chars")
    else:
        print("Empty/None response, attempting retry with simplified prompt...")
        simple_prompt = (
            f"List 3-5 scholarships for an {req.category} student in {req.class_level} in Chhattisgarh. "
            f"Use bullet points, include scheme name and one eligibility reason. NO TABLES."
        )
        messages2 = [
            {"role": "system", "content": "Return bullet points only. NO TABLES."},
            {"role": "user", "content": simple_prompt},
        ]
        completion2 = call_llm(messages2, max_tokens=1200, temperature=0.05)
        if completion2 and completion2.choices and completion2.choices[0].message and completion2.choices[0].message.content:
            eligible_schemes = completion2.choices[0].message.content
            print(f"Retry LLM Response received: {len(eligible_schemes)} chars")
        else:
            print("Retry also failed; falling back to guidance message.")
            eligible_schemes = (
                "• Post Matric Scholarship (OBC/SC/ST) — check category-specific portal\n"
                "• Merit-based state schemes — see School Scholarship portal\n"
                "• Central NSP schemes — verify on https://scholarships.gov.in\n\n"
                "Tip: Tell me a specific scheme you're interested in, and I’ll guide you to apply."
            )

    # Always return a non-null string
    if not isinstance(eligible_schemes, str) or not eligible_schemes.strip():
        eligible_schemes = "No eligible schemes could be listed right now. Please try again or specify your interest."

    print(f"Returning: {eligible_schemes[:80]}...")
    return {"eligible_schemes": eligible_schemes, "student_profile": req.model_dump()}

@app.post("/wizard/application-guide")
def application_guide(req: ApplicationGuideRequest):
    """
    Provide step-by-step application guide for a specific scholarship scheme.
    """
    print(f"\n=== APPLICATION GUIDE ===")
    print(f"Scheme: {req.scheme_name}")
    
    scheme_name = req.scheme_name
    
    # Retrieve context about this specific scheme
    context = ""
    try:
        q_emb = embed_texts([scheme_name + " application process documents"])[0]
        results = collection.query(query_embeddings=[q_emb], n_results=8)
        docs = results.get("documents", [[]])[0]
        context = "\n\n".join(docs) if docs else ""
        print(f"Retrieved {len(docs)} documents for guide")
    except Exception as e:
        print(f"RAG error: {e}")

    profile_str = f"Level: {req.student_profile.class_level}, Category: {req.student_profile.category}, Income: ₹{req.student_profile.family_income if req.student_profile.family_income else 'N/A'}"

    prompt = f"""Provide application guide for this scholarship:

SCHOLARSHIP: {scheme_name}
STUDENT: {profile_str}

REFERENCE INFO:
{context if context else 'Use general knowledge of Chhattisgarh scholarship portals.'}

Write a clear guide with these sections:
1. **Documents Needed** - List all required documents
2. **How to Apply** - Step-by-step process
3. **Portal/Website** - Where to apply online
4. **Deadline** - When to apply (if known)
5. **Amount** - Scholarship value

Keep it under 250 words. Use bullet points. No tables."""

    guide = "Application guide not available. Please check official portals."
    try:
        print("Calling NVIDIA LLM for guide...")
        completion = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful scholarship advisor. Provide clear, actionable application guidance using bullet points."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            top_p=0.9,
            # No explicit max_tokens to let the answer complete
        )
        
        if completion and completion.choices:
            guide = completion.choices[0].message.content or "No guide available"
            print(f"Guide received: {len(guide)} chars")
        else:
            print("Empty guide response")
            
    except Exception as e:
        print(f"Guide LLM Error: {type(e).__name__}: {e}")
        guide = f"⚠️ Error generating guide. Please visit official Chhattisgarh scholarship portal."

    return {"scheme": scheme_name, "application_guide": guide, "student_profile": req.student_profile.model_dump()}

@app.post("/rag/query")
def rag_query(req: RAGQuery):
    q_emb = embed_texts([req.query])[0]
    results = collection.query(query_embeddings=[q_emb], n_results=req.top_k)
    return {
        "ids": results.get("ids", [[]])[0],
        "documents": results.get("documents", [[]])[0],
        "metadatas": results.get("metadatas", [[]])[0],
    }

@app.post("/embeddings")
def get_embeddings(req: RAGQuery):
    vectors = embed_texts([req.query])
    return {"vector": vectors[0]}
