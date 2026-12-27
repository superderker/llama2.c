"""
One-time export of Llama-2-7b-chat into the llama2.c format, using the repo's export.py.
The result goes into the Modal Volume 'llama2-models', where modal_cuda.py picks it up.

Setup (once):
  1. Request access to meta-llama/Llama-2-7b-chat-hf on Hugging Face
  2. modal secret create huggingface-secret HF_TOKEN=hf_xxx

Run:
  modal run modal_export.py
"""
import subprocess

import modal

app = modal.App("llama2-export")

models = modal.Volume.from_name("llama2-models", create_if_missing=True)

export_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "numpy", "sentencepiece", "accelerate")
    .workdir("/root/project")
    .add_local_dir(".", remote_path="/root/project",
                   ignore=[".git", ".venv", "__pycache__", "build"])
)


@app.function(image=export_image, volumes={"/models": models},
              secrets=[modal.Secret.from_name("huggingface-secret")],
              memory=64 * 1024, timeout=3 * 3600)
def export_llama2_chat():
    subprocess.run(
        ["python", "export.py", "/models/llama2_7b_chat.bin",
         "--hf", "meta-llama/Llama-2-7b-chat-hf"],
        check=True,
    )
    models.commit()
    print("Exported to volume 'llama2-models' as llama2_7b_chat.bin")


@app.local_entrypoint()
def main():
    export_llama2_chat.remote()