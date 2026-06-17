import torch
sd = torch.load('saved_models/meta_pigan_g.pth', map_location='cpu')
print('Number of keys:', len(sd.keys()))
for i,k in enumerate(list(sd.keys())[:200]):
    print(i, k)
