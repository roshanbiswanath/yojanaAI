#!/usr/bin/env python3
"""Test the new wizard endpoints"""

import requests
import json

BASE_URL = "http://127.0.0.1:8000"

def test_eligibility():
    """Test the eligibility checker endpoint"""
    print("\n" + "="*60)
    print("Testing POST /wizard/check-eligibility")
    print("="*60)
    
    payload = {
        "class_level": "Class 11-12",
        "category": "SC",
        "family_income": 200000,
        "gender": "Female"
    }
    
    response = requests.post(f"{BASE_URL}/wizard/check-eligibility", json=payload)
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print("\n✓ Eligible Schemes:")
        print(data['eligible_schemes'])
    else:
        print(f"Error: {response.text}")

def test_application_guide():
    """Test the application guide endpoint"""
    print("\n" + "="*60)
    print("Testing POST /wizard/application-guide")
    print("="*60)
    
    payload = {
        "scheme_name": "Post Matric Scholarship for SC/ST",
        "student_profile": {
            "class_level": "Undergraduate",
            "category": "SC",
            "family_income": 200000,
            "gender": "Female"
        }
    }
    
    response = requests.post(f"{BASE_URL}/wizard/application-guide", json=payload)
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print("\n✓ Application Guide:")
        print(data['application_guide'][:500] + "...\n")
    else:
        print(f"Error: {response.text}")

if __name__ == "__main__":
    print("🧪 Testing YojanaAI Wizard Endpoints")
    print("="*60)
    
    test_eligibility()
    test_application_guide()
    
    print("\n" + "="*60)
    print("✓ All tests completed!")
    print("="*60)
