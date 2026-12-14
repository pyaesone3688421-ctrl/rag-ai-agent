import torch
import torch.nn.functional as F

# ==========================================
# PART 1: RAG (Retrieval-Augmented Generation)
# ==========================================
documents = [
    "Company working hours are 9 AM to 5 PM Monday to Friday.",
    "Employees get 15 days of paid annual leave per year.",
    "AI Engineers receive a monthly remote work internet allowance of $50."
]

vocab = {"working": 0, "hours": 1, "leave": 2, "annual": 3, "internet": 4, "allowance": 5, "remote": 6}

def text_to_vector(text):
    vec = torch.zeros(len(vocab))
    for word in text.lower().replace("?", "").replace(".", "").split():
        if word in vocab:
            vec[vocab[word]] += 1.0
    return vec

doc_vectors = torch.stack([text_to_vector(doc) for doc in documents])

def rag_retrieve(user_query):
    query_vec = text_to_vector(user_query)
    similarities = F.cosine_similarity(query_vec.unsqueeze(0), doc_vectors)
    best_doc_idx = torch.argmax(similarities).item()
    return documents[best_doc_idx], similarities[best_doc_idx].item()

query = "How much is the remote internet allowance?"
retrieved_doc, score = rag_retrieve(query)
print("--- PART 1: RAG Document Retrieval ---")
print("User Question:", query)
print(f"Retrieved Context (Score {score:.2f}): {retrieved_doc}")

# ==========================================
# PART 2: AI Agent with Tool Calling
# ==========================================
def calculator_tool(expression):
    return eval(expression)

def database_tool(user_name):
    staff_db = {"Aung Aung": "Senior AI Engineer", "Su Su": "Data Scientist"}
    return staff_db.get(user_name, "User not found")

def ai_agent(prompt):
    print("\n--- PART 2: AI Agent Execution ---")
    print("Agent Received Task:", prompt)
    if "calculate" in prompt.lower():
        math_part = prompt.lower().replace("calculate", "").strip()
        print("Agent Decision: Calling [Calculator Tool]...")
        result = calculator_tool(math_part)
        return f"Final Answer: {result}"
    elif "role of" in prompt.lower():
        name_part = prompt.split("role of")[-1].strip().replace("?", "")
        print("Agent Decision: Calling [Database Tool]...")
        result = database_tool(name_part)
        return f"Final Answer: {name_part} is a {result}."
    else:
        return "Final Answer: Answering directly from AI knowledge."

print(ai_agent("Calculate 125 * 8"))
print(ai_agent("What is the role of Aung Aung?"))
