"""3層BiGRU: --system gru_3layer で利用。"""
from .gru import GRUScorer, train_one_epoch


def build_model(in_dim):
    return GRUScorer(in_dim, num_layers=3, dropout=0.0)
