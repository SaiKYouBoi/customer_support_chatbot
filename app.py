import os

import streamlit as st
from openai import APIError, OpenAI

st.title("Customer Support Chatbot")
st.caption("Demo assistant: it cannot access accounts or perform order actions.")

if st.button("New chat"):
    st.session_state.pop("messages", None)
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "You are a helpful customer support assistant."}
    ]

for message in st.session_state.messages[1:]:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if prompt := st.chat_input("How can I help?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
    try:
        with OpenAI(
            base_url=os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
            api_key="local", timeout=60, max_retries=0,
        ) as client:
            with st.chat_message("assistant"):
                with client.chat.completions.create(
                    model="support-chatbot", messages=st.session_state.messages,
                    temperature=0, max_tokens=128, stream=True,
                ) as stream:
                    answer = st.write_stream(stream)
        if not answer:
            raise ValueError("The model returned an empty reply.")
        st.session_state.messages.append({"role": "assistant", "content": answer})
    except (APIError, ValueError) as error:
        st.session_state.messages.pop()
        st.error(f"Request failed: {error}. Check the API or start a new chat.")
