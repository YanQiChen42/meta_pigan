import torch
from Meta_generateCompare import Generator
from config import LATENT_DIM, GENERATOR_HIDDEN_DIMS, NUM_MATERIALS

MODEL_PATH = './saved_models/meta_pigan_g.pth'

def summarize_state_dict(sd):
    info = {}
    for k, v in sd.items():
        info[k] = tuple(v.size()) if hasattr(v, 'size') else tuple(torch.tensor(v).shape)
    return info


def main():
    print('Loading saved state_dict:', MODEL_PATH)
    sd_saved = torch.load(MODEL_PATH, map_location='cpu')
    print('Saved keys:', len(sd_saved.keys()))

    print('\nInstantiating local Generator with config constants...')
    model = Generator(latent_dim=LATENT_DIM, Physical_dim=8, Meta_Dim=4, num_materials=NUM_MATERIALS, hidden_dims=GENERATOR_HIDDEN_DIMS)
    sd_model = model.state_dict()
    print('Model state_dict keys:', len(sd_model.keys()))

    saved_info = summarize_state_dict(sd_saved)
    model_info = summarize_state_dict(sd_model)

    keys_saved = set(saved_info.keys())
    keys_model = set(model_info.keys())

    only_in_saved = sorted(list(keys_saved - keys_model))
    only_in_model = sorted(list(keys_model - keys_saved))
    common = sorted(list(keys_saved & keys_model))

    print('\nKeys only in saved checkpoint (count={}):'.format(len(only_in_saved)))
    for k in only_in_saved[:20]:
        print('  ', k)
    if len(only_in_saved) > 20:
        print('  ... (+', len(only_in_saved)-20, 'more)')

    print('\nKeys only in local model (count={}):'.format(len(only_in_model)))
    for k in only_in_model[:20]:
        print('  ', k)
    if len(only_in_model) > 20:
        print('  ... (+', len(only_in_model)-20, 'more)')

    print('\nComparing shapes for common keys (show mismatches):')
    mismatch_count = 0
    for k in common:
        s_saved = saved_info[k]
        s_model = model_info[k]
        if s_saved != s_model:
            mismatch_count += 1
            print(f"- {k}: saved={s_saved}  model={s_model}")

    if mismatch_count == 0:
        print('\nAll common keys have matching shapes.')
    else:
        print(f'\nTotal mismatched shapes: {mismatch_count}')

    # Summary of parameter counts
    def total_params(info):
        return sum(int(torch.tensor(shape).prod()) for shape in info.values())

    print('\nTotal params in saved checkpoint:', total_params(saved_info))
    print('Total params in local model:', total_params(model_info))

if __name__ == '__main__':
    main()
