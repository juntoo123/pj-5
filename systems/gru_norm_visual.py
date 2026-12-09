"""映像用の比較実験：入力LayerNormのみ追加。"""
from .gru import GRUScorer, train_one_epoch as _train_one_epoch

NUM_LAYERS = 1  # 層数比較後、採用する層数に変更する


def build_model(in_dim):
    return GRUScorer(in_dim, num_layers=NUM_LAYERS, use_layernorm=True)


def train_one_epoch(model, data, opt, args, dev, rng):
    if args.modality != "visual":
        raise ValueError("gru_norm_visual は visual 専用です。")
    return _train_one_epoch(model, data, opt, args, dev, rng)
