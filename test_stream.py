import json
import sys
import httpx

TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI1ODllNjUwYS03M2FjLTQ0NzUtOTMyOS02NjYwM2NjZTlkNTciLCJleHAiOjE3OTcwNjkyOTgsImlhdCI6MTc5NzA2NTY5OH0.Kmu1d_tqd1V0YHK4gJzlcKvU5-M06SXxR1M_VQQCn3s"
QUERY = " ".join(sys.argv[1:]) or "what exercise on day 2?"

def stream_chat():
    url = "http://localhost:8000/chat"
    headers = {"Authorization": f"Bearer {TOKEN}"}
    sources = []

    with httpx.Client(timeout=120.0) as client:
        with client.stream(
            "POST", url, headers=headers, json={"query": QUERY}
        ) as response:
            if response.status_code != 200:
                print(f"HTTP {response.status_code}: {response.read().decode()}")
                return

            for line in response.iter_lines():
                if not line or not line.startswith("data: "):
                    continue

                data = line[6:]
                if data == "[DONE]":
                    print()
                    break

                payload = json.loads(data)
                if "token" in payload:
                    print(payload["token"], end="", flush=True)
                elif "sources" in payload:
                    sources = payload["sources"]

    if sources:
        print("\nSources:")
        for src in sources:
            page = (
                f" (Page {src['page_number']})"
                if src.get("page_number") is not None
                else ""
            )
            score = (
                f" [score: {src['score']}]"
                if src.get("score") is not None
                else ""
            )
            print(f"  - {src['source']}{page}{score}")

if __name__ == "__main__":
    stream_chat()
