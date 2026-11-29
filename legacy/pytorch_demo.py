import torch;

print('PyTorch:', torch.__version__);
print('CUDA:', torch.version.cuda);
print('GPU available:', torch.cuda.is_available());
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None');
print('Compute capability:', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'N/A')
