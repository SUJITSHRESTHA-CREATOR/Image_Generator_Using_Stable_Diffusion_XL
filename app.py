import streamlit as st
from diffusers import StableDiffusionXLPipeline
import torch


@st.cache_resource
def load_model():
    model_id = "stabilityai/stable-diffusion-xl-base-1.0"
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
    return pipe

pipe = load_model()


st.set_page_config(page_title="Image Generator", page_icon=":camera:", layout="wide")
st.title("Image Generator Using Stable Diffusion XL")

img_description = st.text_input("Enter a description for your image")
number_of_images = st.number_input("Number of images", min_value=1, max_value=5, value=1)

if st.button("Generate Images"):
    with st.spinner("Generating images... please wait"):
        for i in range(number_of_images):
            image = pipe(img_description).images[0]
            st.image(image, caption=f"Image {i+1}")
