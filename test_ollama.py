import requests
import json

def test_ollama():
    host = "http://localhost:11434"
    
    print(f"--- Mengetes Ollama di {host} ---")
    
    # Test 1: Health check / Root
    try:
        r = requests.get(host)
        print(f"1. Health Check (Root): Status {r.status_code}")
        print(f"   Response: {r.text}")
    except Exception as e:
        print(f"1. Health Check (Root): GAGAL - {e}")

    # Test 2: List Models
    try:
        r = requests.get(f"{host}/api/tags")
        print(f"2. List Models (/api/tags): Status {r.status_code}")
        if r.status_code == 200:
            models = r.json().get('models', [])
            print("   Daftar model terinstal:")
            for m in models:
                print(f"   - {m['name']}")
        else:
            print(f"   Response: {r.text}")
    except Exception as e:
        print(f"2. List Models: GAGAL - {e}")

    # Test 3: Simple Generate
    try:
        payload = {
            "model": "llama3", # Pakai model dasar yang ada di screenshot user
            "prompt": "Say hi!",
            "stream": False
        }
        print(f"3. Mencoba Generate dengan model 'llama3'...")
        r = requests.post(f"{host}/api/generate", json=payload, timeout=10)
        print(f"   Status: {r.status_code}")
        if r.status_code == 200:
            print(f"   Response: {r.json().get('response')}")
        else:
            print(f"   Error: {r.text}")
    except Exception as e:
        print(f"3. Generate: GAGAL - {e}")

if __name__ == "__main__":
    test_ollama()
