# Al Noor Maintenance AI Agent

A customer-support AI agent for a fictional maintenance company in Abu Dhabi.

## Features

- Answers company questions using RAG with Gemini embeddings
- Retrieves the most relevant company information before answering
- Returns no information when the question is unrelated to the company
- Books maintenance visits and saves them to a text file
- Rejects fake customer details, invalid UAE mobile numbers, and already-booked times
- Remembers the conversation during the same session
- Handles API and tool errors without crashing

## Tech Stack

- Python
- LangChain
- Google Gemini
- Gemini Embeddings
- uv

## How to Run

Create a `.env` file in the project folder:

```env
GOOGLE_API_KEY=your_key_here
```

Install the dependencies:

```powershell
uv sync
```

Run the agent:

```powershell
uv run python main.py
```

## Example Conversation

```text
You: What are your working hours on Friday?
Agent: On Friday, our working hours are from 2 PM to 10 PM.

You: What warranty do you offer?
Agent: We offer a 30-day warranty on all work.
```