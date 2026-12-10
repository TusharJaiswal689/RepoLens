import json
import sys
import httpx

USER_ID = "6d75f6ee-3ec6-41ac-8001-39f8852366e7"
QUERY = " ".join(sys.argv[1:]) or "what exercise on day 2?"

def stream_chat():
    url = f"http://localhost:8000/chat?{USER_ID}"
    
    with httpx.Client(timeout=120.0) as client:
        with client.stream("POST", url, params={"user_id": USER_ID}, json={"query": QUERY}) as response:
            if response.status_code != 200:
                print(f"HTTP {response.status_code}: {response.read().decode()}")
                return

            for line in response.iter_lines():
                if not line or not line.startswith("data: "):
                    continue

                data = line[6:]
                if data == "[DONE]":
                    print()  # Final newline after stream finishes
                    break

                token = json.loads(data).get("token", "")
                print(token, end="", flush=True)

if __name__ == "__main__":
    stream_chat()
