#!/usr/bin/env python3
"""Quick test script for scholarship bot endpoints."""

import requests
import json

BASE_URL = "http://localhost:8000"

def test_root():
    print("=" * 60)
    print("Testing GET /")
    resp = requests.get(f"{BASE_URL}/")
    print(f"Status: {resp.status_code}")
    print(f"Response: {json.dumps(resp.json(), indent=2)}")
    return resp.status_code == 200

def test_rag_query():
    print("\n" + "=" * 60)
    print("Testing POST /rag/query")
    payload = {
        "query": "Document requirements for post-matric scholarship",
        "top_k": 3
    }
    resp = requests.post(f"{BASE_URL}/rag/query", json=payload)
    print(f"Status: {resp.status_code}")
    result = resp.json()
    print(f"Retrieved {len(result.get('documents', []))} documents")
    if result.get('documents'):
        print(f"First chunk preview: {result['documents'][0][:200]}...")
    return resp.status_code == 200

def test_llm_chat():
    print("\n" + "=" * 60)
    print("Testing POST /llm/chat")
    payload = {
        "message": "What scholarships are available for SC students?",
        "student_profile": {
            "category": "SC",
            "family_income": 150000
        }
    }
    resp = requests.post(f"{BASE_URL}/llm/chat", json=payload)
    print(f"Status: {resp.status_code}")
    result = resp.json()
    print(f"Response: {result.get('answer', 'No answer')}")
    return resp.status_code == 200

if __name__ == "__main__":
    try:
        root_ok = test_root()
        rag_ok = test_rag_query()
        chat_ok = test_llm_chat()
        
        print("\n" + "=" * 60)
        print("Summary:")
        print(f"  Root endpoint: {'✓ OK' if root_ok else '✗ FAILED'}")
        print(f"  RAG query:     {'✓ OK' if rag_ok else '✗ FAILED'}")
        print(f"  LLM chat:      {'✓ OK' if chat_ok else '✗ FAILED'}")
    except Exception as e:
        print(f"Error: {e}")
        print("Is the server running on http://localhost:8000?")
