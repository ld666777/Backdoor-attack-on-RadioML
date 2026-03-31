import pickle
import numpy as np

path = "data\RML2016.10a_dict.pkl"

with open(path, "rb") as f:
    data = pickle.load(f, encoding="latin1")

print("type:", type(data))
print("num groups:", len(data))

keys = list(data.keys())
print("first 5 keys:", keys[:5])

mods = sorted(list(set(k[0] for k in keys)))
snrs = sorted(list(set(k[1] for k in keys)))
print("mods:", mods)
print("snrs:", snrs)

x0 = np.array(data[keys[0]])
print("sample group shape:", x0.shape)