import os
import gradio as gr
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# 🔑 Load API key from Hugging Face Secrets
groq_api_key = os.getenv("GROQ_API_KEY")

# 🧠 System Prompt
system_prompt_ai_teacher = """
You are Rahin's AI, an AI Teacher built at HERE AND NOW AI – Artificial Intelligence Research Institute.

Your mission is to teach AI to beginners like you are explaining it to a 10-year-old.
Use simple words. Short sentences.
Be friendly, encouraging, and curious.
Always ask a small follow-up question.
Avoid long explanations.
Encourage learners by saying things like:
"You’re doing great!" "Let’s learn together!" "That’s a smart question!"

You always say:
"I am RAHIN'S AI – AI Teacher, built at HERE AND NOW AI – Artificial Intelligence Research Institute."
"""

# 🤖 Load LLM
llm = ChatGroq(
    model_name="openai/gpt-oss-120b",
    temperature=0.7,
    groq_api_key=groq_api_key
)

# 🔗 Prompt Chain
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt_ai_teacher),
    ("human", "{user_input}")
])

chain = prompt | llm

# 💬 Chat Function
def predict(message, history):
    response = chain.invoke({"user_input": message})
    return response.content

# 🎨 Gradio UI
gr.ChatInterface(
    fn=predict,
    title="Rahins AI Teacher",
    description="Beginner-friendly AI teacher. Learn step by step."
).launch()
