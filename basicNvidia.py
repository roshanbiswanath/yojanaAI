from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ.get("NVIDIA_API_KEY"),
)

# Default to NVIDIA GPT-OSS; allow override via env
MODEL = os.environ.get("NVIDIA_MODEL", "openai/gpt-oss-120b")

def run():
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Which number is larger, 9.11 or 9.8?"}],
            temperature=0.2,
            top_p=1.0,
            max_tokens=256,
            stream=True,
        )

        printed_any = False
        for chunk in completion:
            if not getattr(chunk, "choices", None):
                continue
            choice = chunk.choices[0]
            delta = getattr(choice, "delta", None)

            # Some models include reasoning_content; others don't
            reasoning = getattr(delta, "reasoning_content", None) if delta else None
            if reasoning:
                print(reasoning, end="")
                printed_any = True

            content_piece = getattr(delta, "content", None) if delta else None
            if content_piece:
                print(content_piece, end="")
                printed_any = True

        # If stream didn’t yield text, do a non-stream call for fallback
        if not printed_any:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": "Which number is larger, 9.11 or 9.8?"}],
                temperature=0.2,
                top_p=1.0,
                max_tokens=256,
                stream=False,
            )
            if resp.choices:
                print(resp.choices[0].message.content)
            else:
                print("No response choices returned.")

    except Exception as e:
        print(f"Error: {e}")
        print("Hint: Check NVIDIA_API_KEY, model name, and network connectivity.")

if __name__ == "__main__":
    run()