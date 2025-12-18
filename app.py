import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

st.title("LLM Fine-Tuning Demo")

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("./fine_tuned_model")
    model = AutoModelForCausalLM.from_pretrained(
        "./fine_tuned_model",
        torch_dtype=torch.float32,
        device_map=None
    )
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

prompt = st.text_area("Enter your prompt:")

if st.button("Generate"):
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.7,
            do_sample=True
        )
    st.write(tokenizer.decode(outputs[0], skip_special_tokens=True))
