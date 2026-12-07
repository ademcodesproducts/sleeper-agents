import modal

app = modal.App("sleeper-smoke")
img = modal.Image.debian_slim(python_version="3.11").pip_install("torch")

@app.function(image=img, gpu="L40S", timeout=300)
def check():
    import torch
    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}

@app.local_entrypoint()
def main():
    print(check.remote())
