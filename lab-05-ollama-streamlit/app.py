import os
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="MLOps", page_icon="💬")
st.title("Инженерный помощник")
st.caption("mlops-bot · Qwen 2.5 7B · Ollama")
base = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
client = OpenAI(base_url=base + "/v1", api_key="ollama")
if "messages" not in st.session_state:
    st.session_state.messages = []
history = st.session_state.messages
if st.sidebar.button("Новый диалог"):
    history.clear()
for message in history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Задайте вопрос"):
    history.append({"role": "user", "content": prompt})
    st.chat_message("user").markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Генерация ответа"):
                stream = client.chat.completions.create(
                    model="mlops-bot", messages=history,
                    stream=True, max_tokens=384)
                answer = st.write_stream(stream)
            history.append({"role": "assistant", "content": answer})
        except Exception as error:
            st.error(str(error))
            history.pop()
