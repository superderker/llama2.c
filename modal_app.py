"""
Build and test run.cu on Modal.

  # compile + compare CUDA output against the CPU run.c
  modal run modal_cuda.py

  # chat, typing live in your terminal (note the -i)
  modal run -i modal_cuda.py --mode chat

  # chat from a fixed script of messages, no typing needed ("|" separates turns)
  modal run modal_cuda.py --mode chat --messages "Hi!|What is the capital of France?"

  # a real chat model (Llama-2-7B-chat). One-time export first, see modal_export.py
  modal run modal_export.py
  modal run -i modal_cuda.py --mode chat --model llama2-7b-chat
"""
import os
import subprocess

import modal

app = modal.App("cuda-compiler")

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.0-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("build-essential", "cmake", "git", "wget")
    # small test model baked into the image (cached after the first build)
    .run_commands(
        "mkdir -p /root/models && wget -q "
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin "
        "-O /root/models/stories15M.bin"
    )
    .workdir("/root/project")
    # add_local_dir must stay the last step
    .add_local_dir(
        ".",
        remote_path="/root/project",
        ignore=[".git", ".venv", "__pycache__", "build"],
    )
)

# persistent storage for big exported models
models = modal.Volume.from_name("llama2-models", create_if_missing=True)

MODELS = {
    # stories15M is NOT chat-tuned: it exercises the chat code path but answers with stories
    "stories15M": "/root/models/stories15M.bin",
    # ~27 GB fp32 file, needs a GPU with >= 40 GB
    "llama2-7b-chat": "/models/llama2_7b_chat.bin",
}


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def build():
    # compile directly with nvcc so this doesn't depend on which Makefile is in the folder.
    # -arch=native works because a GPU is attached to the container.
    cmd = ["nvcc", "-O3", "-arch=native", "-o", "runcuda", "run.cu", "-lm"]
    rc, out, err = sh(cmd)
    if rc != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{err or out}")
    if not os.path.exists("runcuda"):
        raise RuntimeError("nvcc finished but ./runcuda was not created")
    print(f"built ./runcuda ({' '.join(cmd)})")


def build_cpu():
    cmd = ["gcc", "-O3", "-o", "run", "run.c", "-lm"]
    rc, out, err = sh(cmd)
    if rc != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{err or out}")


def chat_impl(model_path, messages, system, steps, temperature):
    build()
    cmd = [
        # stdbuf: unbuffered stdout so tokens and the "User: " prompt show up immediately
        "stdbuf", "-o0", "./runcuda", model_path,
        "-z", "tokenizer.bin", "-m", "chat",
        "-y", system,  # pass the system prompt so it isn't asked for on stdin
        "-n", str(steps), "-t", str(temperature),
    ]

    if messages:
        # scripted: feed every turn up front; run.cu stops when the input runs out
        turns = [m.strip() for m in messages.split("|") if m.strip()]
        for i, t in enumerate(turns, 1):
            print(f"[turn {i}] {t}")
        print()
        subprocess.run(cmd, input="\n".join(turns) + "\n", text=True)
        return

    # interactive: your terminal's input is forwarded into this container
    modal.interact()
    print("Chatting with the CUDA build. Type /quit to stop.\n")
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True)
    try:
        while p.poll() is None:
            try:
                line = input()
            except EOFError:
                break
            if line.strip() in ("/quit", "/exit"):
                break
            p.stdin.write(line + "\n")
            p.stdin.flush()
    except BrokenPipeError:
        pass  # runcuda exited (e.g. hit the -n / seq_len token limit)
    finally:
        if p.stdin and not p.stdin.closed:
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
        p.wait()
    if p.returncode not in (0, None):
        print(f"\nruncuda exited with code {p.returncode}")


@app.function(image=image, gpu="T4", timeout=600)
def test_compare(prompt: str, steps: int):
    """Compile run.cu and run.c, run both greedily, compare the text."""
    print(sh(["nvidia-smi", "-L"])[1])
    try:
        build()
        build_cpu()
    except RuntimeError as e:
        return False, str(e)

    args = ["/root/models/stories15M.bin", "-z", "tokenizer.bin", "-t", "0",
            "-n", str(steps), "-i", prompt]
    rc, gpu_out, gpu_err = sh(["./runcuda", *args])
    if rc != 0:
        return False, f"runcuda crashed:\n{gpu_err}"
    _, cpu_out, cpu_err = sh(["./run", *args])

    return True, (
        f"--- CUDA ---\n{gpu_out}{gpu_err}\n"
        f"--- CPU  ---\n{cpu_out}{cpu_err}\n"
        f"identical output: {gpu_out.strip() == cpu_out.strip()}"
    )


@app.function(image=image, gpu="T4", timeout=1800)
def chat_small(messages: str, system: str, steps: int, temperature: float):
    chat_impl(MODELS["stories15M"], messages, system, steps, temperature)


@app.function(image=image, gpu="A100-40GB", volumes={"/models": models},
              memory=48 * 1024, timeout=3600)
def chat_7b(messages: str, system: str, steps: int, temperature: float):
    if not os.path.exists(MODELS["llama2-7b-chat"]):
        print("Model not found. Run once first:  modal run modal_export.py")
        return
    chat_impl(MODELS["llama2-7b-chat"], messages, system, steps, temperature)


@app.local_entrypoint()
def main(
    mode: str = "test",                 # test | chat
    model: str = "stories15M",          # stories15M | llama2-7b-chat
    prompt: str = "Once upon a time",   # test mode prompt
    messages: str = "",                 # chat: "msg1|msg2|..." ; empty = interactive
    system: str = "You are a helpful assistant.",
    steps: int = 0,                     # 0 = model's max sequence length
    temperature: float = 0.7,
):
    if mode == "test":
        ok, report = test_compare.remote(prompt, steps or 128)
        print("SUCCESS" if ok else "FAILED")
        print(report)
    elif mode == "chat":
        fn = {"stories15M": chat_small, "llama2-7b-chat": chat_7b}.get(model)
        if fn is None:
            raise SystemExit(f"unknown model {model!r}, choose from {list(MODELS)}")
        fn.remote(messages, system, steps, temperature)
    else:
        raise SystemExit("mode must be 'test' or 'chat'")
    
#  modal shell modal_app.py::chat_small
# nvcc -O3 -arch=native -o runcuda run.cu -lm
# ./runcuda /root/models/stories15M.bin -m chat