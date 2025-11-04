import torch

def check_pytorch_gpu():
    print("PyTorch Version:", torch.__version__)
    print("CUDA Version:", torch.version.cuda)
    if torch.cuda.is_available():
        print("CUDA GPU erkannt:", torch.cuda.get_device_name(0))
        print("CUDA ist verfügbar:", torch.cuda.is_available())
    else:
        print("Keine CUDA-fähige GPU gefunden oder CUDA nicht verfügbar.")

if __name__ == "__main__":
    check_pytorch_gpu()