# Al Noor Maintenance AI Agent

A customer-support AI agent for a fictional maintenance company in Abu Dhabi.

## Features

- Answers company questions using RAG with Gemini embeddings
- Retrieves the most relevant company information before answering
- Books maintenance visits and saves them to a text file
- Rejects fake customer details and already-booked times
- Remembers the conversation during the same session
- Includes a calculator tool

## Tech Stack

- Python
- LangChain
- Google Gemini
- Gemini Embeddings
- uv

## How to Run

Create a `.env` file with your Gemini API key:

```env
GOOGLE_API_KEY=your_key_here