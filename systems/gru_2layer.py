"""2層BiGRU: --system gru_2layer で利用。"""
from .gru import GRUScorer, train_one_epoch


def build_model(in_dim):
    return GRUScorer(in_dim, num_layers=2, dropout=0.0)
