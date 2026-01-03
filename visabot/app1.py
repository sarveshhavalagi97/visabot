# CREATE A NEW FILE NAMED app.py AND ADD THIS CODE

import streamlit as st
import uuid
from langchain_core.messages import HumanMessage

# Import the factory function from your chatbot logic file
from visachatbot4 import get_chatbot_app

# --- Page Configuration ---
st.set_page_config(
    page_title="Global Visa AI Assistant",
    page_icon="🛂",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- App Styling ---
st.markdown("""
<style>
    .st-emotion-cache-16txtl3 {
        padding: 2rem 1rem 1rem;
    }
    .st-emotion-cache-janbn0 {
        background-color: #f0f2f6;
    }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.title("🛂 Global Visa AI Assistant")
st.caption("Your intelligent guide for visa costs, documents, and options, powered by AI-driven database queries.")

# --- Chatbot Initialization ---
# Use Streamlit's caching to initialize the chatbot app only once per session.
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
    # Greet the user on their first visit in a session
    st.session_state.messages.append(
        {"role": "assistant", "content": "Hello! How can I help you with your visa questions today? Ask me about visa costs, documents, or available options for any country."}
    )

# --- Display Chat History ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"], unsafe_allow_html=True)

# --- Handle User Input ---
if prompt := st.chat_input("e.g., Show me tourist visa costs for usa"):
    
    # Add user message to session state and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # --- Call the LangGraph Chatbot ---
    with st.chat_message("assistant"):
        with st.spinner("🔍 Analyzing your query and searching the database..."):
            # Prepare the configuration for the LangGraph app
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            
            # Prepare the input
            messages = [HumanMessage(content=prompt)]
            
            # Invoke the chatbot app
            result = app.invoke({"messages": messages}, config=config)
            
            # Extract the final response
            response = result['messages'][-1].content
            
            # Display the response
            st.markdown(response, unsafe_allow_html=True)
    
    # Add assistant response to session state
    st.session_state.messages.append({"role": "assistant", "content": response})