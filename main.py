import math
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from models import get_model

load_dotenv()

BASE_DIR = Path(__file__).parent
COMPANY_FILE = BASE_DIR / "company.txt"
BOOKINGS_FILE = BASE_DIR / "bookings.txt"

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")


def similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    return dot / (length_a * length_b)


with open(COMPANY_FILE, encoding="utf-8") as file:
    company_lines = [line.strip() for line in file if line.strip()]

company_vectors = embeddings.embed_documents(company_lines)


@tool
def company_info(question: str) -> str:
    """Search Al Noor Maintenance information for services, areas, working hours, visit fee, warranty, and phone number."""
    question_vector = embeddings.embed_query(question)

    scores = [
        (similarity(question_vector, vector), line)
        for line, vector in zip(company_lines, company_vectors)
    ]
    scores.sort(reverse=True)

    relevant = [line for score, line in scores if score >= 0.65]

    if not relevant:
        return "No relevant company information found."

    return "\n".join(relevant[:2])


@tool
def book_visit(name: str, phone: str, problem: str, time: str) -> str:
    """Save a maintenance visit booking with customer name, phone, problem, and preferred time."""
    fake_names = {"customer", "valued customer", "unknown", ""}
    if name.strip().lower() in fake_names or phone.strip() == "0500000000":
        return "Booking not saved. Ask the customer for their real name and phone number."

    clean_phone = phone.replace(" ", "").replace("-", "")

    if len(clean_phone) != 10 or not clean_phone.startswith("05") or not clean_phone.isdigit():
        return "Booking not saved. Ask the customer for a valid UAE mobile number."

    try:
        with open(BOOKINGS_FILE, encoding="utf-8") as file:
            existing_bookings = file.readlines()
    except FileNotFoundError:
        existing_bookings = []

    for booking in existing_bookings:
        parts = [part.strip() for part in booking.split("|")]
        if len(parts) >= 4 and parts[3].lower() == time.strip().lower():
            return "Booking not saved. This time is already booked. Ask the customer for another time."

    with open(BOOKINGS_FILE, "a", encoding="utf-8") as file:
        file.write(f"{name} | {clean_phone} | {problem} | {time}\n")

    return "Booking saved."


model = get_model()
model_with_tools = model.bind_tools([company_info, book_visit])

tools = {
    "company_info": company_info,
    "book_visit": book_visit,
}

history = [
    (
        "system",
        "You are a helpful customer support agent for Al Noor Maintenance. "
        "When the customer asks about services, areas, working hours, fees, warranty, or phone, "
        "use the company_info tool and answer only from its result. "
        "When the customer wants to book a visit, ask for name, phone, problem, and preferred time "
        "if any are missing, then use the book_visit tool. "
        "If book_visit says the booking was not saved, tell the customer clearly and ask for the "
        "missing or correct information. Never say a booking is confirmed unless book_visit "
        "returns 'Booking saved.' Answer briefly.",
    ),
]

while True:
    user_text = input("You: ")

    if user_text == "exit":
        break

    history.append(("human", user_text))

    try:
        response = model_with_tools.invoke(history)

        while response.tool_calls:
            history.append(response)

            for tool_call in response.tool_calls:
                selected_tool = tools.get(tool_call["name"])

                if selected_tool is None:
                    result = "This tool is not available."
                else:
                    result = selected_tool.invoke(tool_call["args"])

                history.append(
                    ToolMessage(content=str(result), tool_call_id=tool_call["id"])
                )

            response = model_with_tools.invoke(history)

    except Exception as error:
        print("Agent: Sorry, something went wrong. Please try again.")
        print("Error:", error)
        continue

    print("Agent:", response.text)
    history.append(("ai", response.text))