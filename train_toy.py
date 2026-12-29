import torch
from torch import randn
from torch.utils.data import Dataset
from torch.optim import Adam

from transfusion_pytorch import ModalitySample, Transfusion, print_modality_sample

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

def divisible_by(num, den):
    return (num % den) == 0

model = Transfusion(
    num_text_tokens = 8,
    dim_latent = 16,
    modality_default_shape = (2,),
    transformer = dict(
        dim = 64,
        depth = 1,
        dim_head = 8,
        heads = 2
    )
).to(device)

class MockDataset(Dataset):
    def __len__(self):
        return 100

    def __getitem__(self, idx):
        return ModalitySample.of(torch.ones((1,), dtype = torch.long), randn(2, 16))

def cycle(iter_dl):
    while True:
        for batch in iter_dl:
            yield batch

mock_dataset = MockDataset()

dataloader = model.create_dataloader(mock_dataset, batch_size = 4)
iter_dl = cycle(dataloader)

optimizer = Adam(model.parameters(), lr = 3e-4)

# train loop

for step in range(1, 10_000 + 1):

    loss = model(next(iter_dl))
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)

    optimizer.step()
    optimizer.zero_grad()

    print(f'{step}: {loss.item():.3f}')

    # eval

    if divisible_by(step, 100):
        one_multimodal_sample = model.sample()
        print_modality_sample(one_multimodal_sample)
