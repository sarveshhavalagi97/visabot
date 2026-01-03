# app.py - Updated with proper markdown rendering

import streamlit as st
import uuid
from langchain_core.messages import HumanMessage

# Import the factory function from your chatbot logic file
from visachatbot2 import get_chatbot_app

st.set_page_config(page_title="Visa Info Chatbot", page_icon="🛂", layout="wide")

st.title("🛂 Visa Information Assistant")
st.caption("Your AI-powered guide for global visa requirements.")

# Use Streamlit's caching to initialize the chatbot app only once.
@st.cache_resource
def initialize_chatbot():
    """Initializes and returns the compiled LangGraph app."""
    return get_chatbot_app()

app = initialize_chatbot()

# --- Session State Management ---
# This is crucial for maintaining a continuous conversation for each user.

# 1. Initialize session state for messages if it doesn't exist.
if "messages" not in st.session_state:
    st.session_state.messages = []

# 2. Initialize a unique thread_id for the conversation if it doesn't exist.
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    # Optional: Greet the user on their first visit in a session
    st.session_state.messages.append(
        {"role": "assistant", "content": "Hello! How can I help you with your visa questions today?"}
    )

# --- Display Chat History ---
# Loop through the message history stored in the session state and display it.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        # Ensure proper rendering of line breaks
        content = message["content"].replace('\\n', '\n')
        st.markdown(content)

# --- Handle User Input ---
# Create a chat input box at the bottom of the page.
if prompt := st.chat_input("Ask about visa costs, documents, age limits..."):
    
    # Add the user's message to the session state and display it.
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # --- Call the LangGraph Chatbot ---
    # Display a spinner while the bot is thinking.
    with st.spinner("Thinking..."):
        # Prepare the configuration for the LangGraph app, using the session's thread_id.
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        
        # Prepare the input for the LangGraph app.
        messages = [HumanMessage(content=prompt)]
        
        # Invoke the chatbot app.
        result = app.invoke({"messages": messages}, config=config)
        
        # The final response is in the 'messages' of the last state.
        response = result['messages'][-1].content

    # Add the assistant's response to the session state and display it.
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        # Ensure proper rendering of line breaks in the response
        formatted_response = response.replace('\\n', '\n')
        st.markdown(formatted_response)