import torch

path = r".\runs\badnets_cldnn_3epochs\checkpoint.pt"
ckpt = torch.load(path, map_location="cpu")

print(type(ckpt))

if isinstance(ckpt, dict):
    print("keys:")
    for k in ckpt.keys():
        print(" -", k)
else:
    print("This checkpoint is not a dict.")