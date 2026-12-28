"""Entry point of the Hugging Face Space."""

import gradio as gr
import spaces

from src.deployment.app import build_app


@spaces.GPU
def zerogpu_placeholder() -> None:
    """ZeroGPU needs one decorated function. It is never called: LightGBM runs on CPU."""


build_app().launch(theme=gr.themes.Soft())
