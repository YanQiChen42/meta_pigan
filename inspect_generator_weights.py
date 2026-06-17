import torch
from Meta_generateCompare import Generator
from config import LATENT_DIM, GENERATOR_HIDDEN_DIMS, NUM_MATERIALS

MODEL_PATH = './saved_models/meta_pigan_g.pth'

def main():
    device='cpu'
    model = Generator(latent_dim=LATENT_DIM, Physical_dim=8, Meta_Dim=4, num_materials=NUM_MATERIALS, hidden_dims=GENERATOR_HIDDEN_DIMS)
    sd = torch.load(MODEL_PATH, map_location='cpu')
    model.load_state_dict(sd)
    # find last linear layer
    last_linear = None
    for m in reversed(list(model.model)):
        if hasattr(m, 'weight') and hasattr(m, 'bias'):
            last_linear = m
            break
    if last_linear is None:
        print('No linear layer found')
        return
    w = last_linear.weight.data.numpy()
    b = last_linear.bias.data.numpy()
    print('Last linear weight shape:', w.shape)
    print('weight mean,std,abs_mean:', w.mean(), w.std(), (abs(w)).mean())
    print('bias mean,std,abs_mean:', b.mean(), b.std(), (abs(b)).mean())

if __name__=='__main__':
    main()
