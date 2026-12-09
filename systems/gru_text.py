"""字幕用の基準モデル：1層BiGRU、追加の改善処理なし。"""
from .gru import GRUScorer, train_one_epoch as _train_one_epoch

NUM_LAYERS = 1


def build_model(in_dim):
    return GRUScorer(in_dim, num_layers=NUM_LAYERS)


def train_one_epoch(model, data, opt, args, dev, rng):
    if args.modality != "text":
        raise ValueError("gru_text は text 専用です。")
    return _train_one_epoch(model, data, opt, args, dev, rng)
