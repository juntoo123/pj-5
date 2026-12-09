"""音声用の比較実験：出力特徴量へのDropout 0.1。"""
from .gru import GRUScorer, train_one_epoch as _train_one_epoch

NUM_LAYERS = 1  # 層数比較後、採用する層数に変更する
OUTPUT_DROPOUT = 0.1


def build_model(in_dim):
    return GRUScorer(
        in_dim, num_layers=NUM_LAYERS, output_dropout=OUTPUT_DROPOUT
    )


def train_one_epoch(model, data, opt, args, dev, rng):
    if args.modality != "audio":
        raise ValueError("gru_dropout01_audio は audio 専用です。")
    return _train_one_epoch(model, data, opt, args, dev, rng)
