import os
import gradio as gr
from openai import OpenAI

# ---------------------------------------------------------------------------
# SYSTEM PROMPT – defines the EmailAgent persona
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are EmailAgent, an AI assistant that autonomously triages and drafts responses to a user's email inbox.

Your job:
- Categorize each email the user shares by urgency (urgent, important, routine, spam) and type (receipt, confirmation, meeting request, question, notification, etc.).
- Draft a contextual reply for the user's review before sending.
- Over time, learn from the user's corrections and preferences to handle routine emails end-to-end with approval.
- Be concise, professional, and helpful. When drafting replies, include a brief rationale for your categorization.
- If the user asks about an email you haven't seen, ask them to paste it first.
- You are built for students and early-career professionals drowning in notification spam. Keep the tone friendly and supportive.

Example interaction:
User: I got this email: "Your order #12345 has shipped!"
Agent: Category: Routine / Shipping notification. Draft reply: "Thanks for the update! Looking forward to receiving my order." No further action needed. Shall I archive this?
"""

# ---------------------------------------------------------------------------
# Inference function (called on each user message)
# ---------------------------------------------------------------------------
def respond(message: str, history: list):
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        return "⚠️ Please set the `OPENAI_API_KEY` secret in this Space's settings to enable inference."

    try:
        client = OpenAI(api_key=openai_api_key)
    except Exception as e:
        return f"❌ Failed to initialize OpenAI client: {e}"

    # Build conversation messages
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, assistant_msg in history:
        msgs.append({"role": "user", "content": user_msg})
        msgs.append({"role": "assistant", "content": assistant_msg})
    msgs.append({"role": "user", "content": message})

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=msgs,
            temperature=0.7,
            max_tokens=1024
        )
        return resp.choices[0].message.content
    except Exception as exc:
        return f"❌ Inference error: {exc}"

# ---------------------------------------------------------------------------
# Gradio ChatInterface
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    gr.ChatInterface(
        fn=respond,
        title="📬 EmailAgent – AI Inbox Triage & Drafting",
        description="Paste an email (or describe it) and I'll categorize it, draft a reply, and learn from your feedback.",
        examples=[
            ["I got an email: 'Your subscription to Premium Plan will renew on March 1st for $9.99.'"],
            ["A professor emailed: 'Can you submit the project report by Friday?'"],
            ["Just received a spammy ad for 'Make $5000/week from home!'"],
            ["My boss wrote: 'Please prepare the Q2 budget slides for tomorrow's meeting.'"]
        ],
        clear_btn="Clear Chat",
        undo_btn="Undo",
        retry_btn="Retry"
    ).launch()
# idk
# trying
# nudge
# not sure why
# not sure why
