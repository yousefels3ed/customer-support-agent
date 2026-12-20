import math
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

def similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    return dot / (length_a * length_b)

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

from models import get_model


@tool
def calculator(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


@tool
def company_info(question: str) -> str:
    """Search Al Noor Maintenance information for services, areas, working hours, visit fee, warranty, and phone number."""
    with open("company.txt", encoding="utf-8") as file:
        lines = [line.strip() for line in file if line.strip()]

    line_vectors = embeddings.embed_documents(lines)
    question_vector = embeddings.embed_query(question)

    scores = [
        (similarity(question_vector, vector), line)
        for line, vector in zip(lines, line_vectors)
    ]
    scores.sort(reverse=True)

    return "\n".join(line for score, line in scores[:2])


@tool
def book_visit(name: str, phone: str, problem: str, time: str) -> str:
    """Save a maintenance visit booking with customer name, phone, problem, and preferred time."""
    fake_names = {"customer", "valued customer", "unknown", ""}
    if name.strip().lower() in fake_names or phone.strip() == "0500000000":
        return "Booking not saved. Ask the customer for their real name and phone number."

    try:
     with open("bookings.txt", encoding="utf-8") as file:
        existing_bookings = file.readlines()
    except FileNotFoundError:
     existing_bookings = []

    for booking in existing_bookings:
     parts = booking.strip().split("|")
    if len(parts) >= 4 and parts[3].strip().lower() == time.strip().lower():
        return "Booking not saved. This time is already booked. Ask the customer for another time."
    with open("bookings.txt", "a", encoding="utf-8") as file:
        file.write(f"{name} | {phone} | {problem} | {time}\n")
    return "Booking saved."


model = get_model()
model_with_tools = model.bind_tools([calculator, company_info, book_visit])

tools = {
    "calculator": calculator,
    "company_info": company_info,
    "book_visit": book_visit,
}

history = [
    ("system", "You are a helpful customer support agent for Al Noor Maintenance. When the customer asks about services, areas, working hours, fees, warranty, or phone, use the company_info tool and answer only from its result. When the customer wants to book a visit, ask for name, phone, problem, and preferred time if any are missing, then use the book_visit tool. Answer briefly."),
]

while True:
    user_text = input("You: ")

    if user_text == "exit":
        break

    history.append(("human", user_text))

    response = model_with_tools.invoke(history)

    if response.tool_calls:
        history.append(response)

        for tool_call in response.tool_calls:
            selected_tool = tools[tool_call["name"]]
            result = selected_tool.invoke(tool_call["args"])

            history.append(
                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
            )

        response = model_with_tools.invoke(history)

    print("Agent:", response.text)
    history.append(("ai", response.text))