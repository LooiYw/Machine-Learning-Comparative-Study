"""
Collaborative Neural Generative Embedding (C-NGE) for rating prediction on MovieLens 1M.

Reference: Nahta et al., "A Deep Collaborative Neural Generative Embedding for Rating
Prediction in Movie Recommendation Systems", CMES 144(1), 2025.

Three modules, as in the paper:
  R-NGE : user / movie latent vectors are *generated* with the reparameterization
          trick, z = mu + sigma * eps, where eps comes from the user / movie metadata
          (metadata acts as the sampled noise). The pseudo-rating branch is the
          element-wise product z_u * z_i.
  M-NE  : user and movie metadata -> embedding layer -> 3-layer ReLU MLP
          (each layer half the size of the previous one).
  C-NGE : concatenation of the R-NGE and M-NE outputs -> linear output layer.

Requires: torch (with CUDA), numpy, pandas, pyarrow, scikit-learn, psutil
"""
import inspect
import random

import numpy as np
import torch
import torch.nn as nn

from preprocessing import load_ratings_scaled, load_ratings_preprocessed
from models.ncf import run_datasets, set_seed, split_user_item_features

# ---- Execution Setup (GPU + Seed 42) -----------------------------------------
SEED = 42

# ---- Best Hyperparameters from Nahta et al. (2025) ---------------------------
EMBED_DIM = 256               # Best RMSE achieved at K = 256 (Fig. 4)
META_DIM = 16                 # Metadata embedding dimension K1, K2 (Section 5.6 example)
MLP_LAYERS = (64, 32, 16)     # 3-layer halving ReLU MLP (Section 5.7; 32->16->8 also tested)
DROPOUT = 0.2                 # Lowest validation RMSE on MovieLens 1M at 20% (Fig. 5)
LEARNING_RATE = 0.001         # Evaluated {0.0001, 0.0005, 0.001}
BATCH_SIZE = 512              # Evaluated {128, 256, 512} (1024 is not in the paper)
WEIGHT_DECAY = 1e-5           # Not used in the paper (standard Adam without L2 penalty)

# Labels are split on the first '_' by save_results: Algorithm 'C-NGE', Dataset 'preprocessed'/'scaled'
DATASETS = [
    ('C-NGE_PREPROCESSED', load_ratings_preprocessed),
    ('C-NGE_SCALED', load_ratings_scaled),
]


def setup_gpu_and_seed(seed: int = SEED, require_gpu: bool = True) -> torch.device:
    """Configures CUDA GPU execution and locks all RNGs to `seed`."""
    if not torch.cuda.is_available():
        msg = (
            "CUDA GPU is NOT available to PyTorch.\n"
            f"  PyTorch version : {torch.__version__}\n"
            f"  CUDA built with : {torch.version.cuda}\n"
            "Install the CUDA-enabled PyTorch build:\n"
            "  pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128"
        )
        if require_gpu:
            raise RuntimeError(msg)
        print(f"[WARNING] {msg}\nFalling back to CPU.", flush=True)
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        gpu_name = torch.cuda.get_device_name(device)
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        print(f"Using GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | CUDA {torch.version.cuda}", flush=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)
    print(f"Configured deterministic seed: {seed}", flush=True)
    return device


class CNGE(nn.Module):
    def __init__(self, n_users, n_movies, user_idx, item_idx, embed_dim=EMBED_DIM,
                 meta_dim=META_DIM, mlp_layers=MLP_LAYERS, dropout=DROPOUT, global_mean=3.5):
        super().__init__()
        # Which columns of the side-feature matrix are user metadata / movie metadata
        self.register_buffer('user_idx', torch.tensor(user_idx, dtype=torch.long))
        self.register_buffer('item_idx', torch.tensor(item_idx, dtype=torch.long))
        n_user_meta, n_item_meta = len(user_idx), len(item_idx)

        # ---- R-NGE: generated user / movie embeddings --------------------------
        self.user_mu = nn.Embedding(n_users, embed_dim)
        self.user_sigma = nn.Embedding(n_users, embed_dim)
        self.movie_mu = nn.Embedding(n_movies, embed_dim)
        self.movie_sigma = nn.Embedding(n_movies, embed_dim)

        # Metadata -> noise term eps
        self.user_noise = nn.Linear(n_user_meta, embed_dim)
        self.movie_noise = nn.Linear(n_item_meta, embed_dim)

        # ---- M-NE: metadata embedding + deep MLP -------------------------------
        self.user_meta = nn.Linear(n_user_meta, meta_dim)      # embedding layer for user metadata
        self.movie_meta = nn.Linear(n_item_meta, meta_dim)     # embedding layer for movie metadata
        layers, in_dim = [], 2 * meta_dim
        for out_dim in mlp_layers:
            layers += [nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = out_dim
        self.mne = nn.Sequential(*layers)

        # ---- C-NGE: fuse R-NGE and M-NE ----------------------------------------
        self.head = nn.Linear(embed_dim + mlp_layers[-1], 1)
        # Initialize output bias directly to the global mean rating
        nn.init.constant_(self.head.bias, global_mean)

        for emb in (self.user_mu, self.user_sigma, self.movie_mu, self.movie_sigma):
            nn.init.normal_(emb.weight, std=0.01)

    def forward(self, user, movie, features):
        user_meta = features[:, self.user_idx]
        movie_meta = features[:, self.item_idx]

        # R-NGE: z = mu + sigma * eps
        eps_u = self.user_noise(user_meta)
        eps_i = self.movie_noise(movie_meta)
        z_u = self.user_mu(user) + self.user_sigma(user) * eps_u
        z_i = self.movie_mu(movie) + self.movie_sigma(movie) * eps_i
        phi_r = z_u * z_i

        # M-NE
        m_in = torch.cat([self.user_meta(user_meta), self.movie_meta(movie_meta)], dim=1)
        phi_m = self.mne(m_in)

        # C-NGE: concatenate -> linear output
        return self.head(torch.cat([phi_r, phi_m], dim=1)).squeeze(1)


def main():
    device = setup_gpu_and_seed(seed=SEED, require_gpu=True)

    def make_builder(info):
        user_idx, item_idx = split_user_item_features(info['feature_cols'])
        return lambda: CNGE(
            info['n_users'], info['n_movies'], user_idx, item_idx,
            embed_dim=EMBED_DIM,
            meta_dim=META_DIM,
            mlp_layers=MLP_LAYERS,
            dropout=DROPOUT,
            global_mean=info['global_mean']
        ).to(device)

    hparams = {
        'embed_dim': EMBED_DIM,
        'meta_dim': META_DIM,
        'mlp_layers': MLP_LAYERS,
        'dropout': DROPOUT,
        'lr': LEARNING_RATE,
        'batch_size': BATCH_SIZE,
        'weight_decay': WEIGHT_DECAY,
        'seed': SEED,
    }

    sig = inspect.signature(run_datasets)
    extra_kwargs = {}
    if 'batch_size' in sig.parameters:
        extra_kwargs['batch_size'] = BATCH_SIZE
    if 'lr' in sig.parameters:
        extra_kwargs['lr'] = LEARNING_RATE
    if 'weight_decay' in sig.parameters:
        extra_kwargs['weight_decay'] = WEIGHT_DECAY
    if 'device' in sig.parameters:
        extra_kwargs['device'] = device
    if 'seed' in sig.parameters:
        extra_kwargs['seed'] = SEED
    if 'seeds' in sig.parameters:
        extra_kwargs['seeds'] = (SEED,)

    run_datasets(
        DATASETS,
        make_builder,
        hparams,
        use_features=True,
        **extra_kwargs
    )


if __name__ == "__main__":
    main()