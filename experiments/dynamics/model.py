"""Small contextual mixture with two readouts; own-target histories are absent."""
import torch
from torch import nn

TARGET_ROWS = [0, 1, 2, 6, 8, 9]
COMMAND_COLS = [7, 8, 9, 10, 11, 12]  # relative to the14 context columns
MODES = ('dense', 'sparse', 'physical', 'shuffled')


class ContextBranch(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        self.encoder = nn.Linear(5, 16)
        self.weight = nn.Parameter(torch.empty(2, 15, 14, 21))
        self.bias = nn.Parameter(torch.zeros(2, 15, 14))
        self.logits = nn.Parameter(torch.empty(15, 14))
        nn.init.normal_(self.weight, std=.02)
        nn.init.normal_(self.logits, std=.01)
        with torch.no_grad():
            self.weight[1].zero_()

    def graph(self):
        allowed = torch.ones_like(self.logits, dtype=torch.bool)
        if self.mode != 'dense':
            allowed.zero_().scatter_(1, self.logits.topk(3, dim=1).indices, True)
        return self.logits.masked_fill(~allowed, float('-inf')).softmax(1), allowed

    def forward(self, history):
        assert history.shape[1:] == (14, 5)
        features = torch.cat((history, self.encoder(history).relu()), dim=-1)
        edge = torch.einsum('bsd,htsd->bhts', features, self.weight) + self.bias
        weights, _ = self.graph()
        prediction = (edge * weights).sum(-1)
        return prediction[:, 0], prediction[:, 1]

    def prior_loss(self):
        if self.mode not in ('physical', 'shuffled'):
            return self.logits.sum() * 0
        columns = COMMAND_COLS if self.mode == 'physical' else COMMAND_COLS[1:] + COMMAND_COLS[:1]
        return -self.logits.log_softmax(1)[TARGET_ROWS, columns].mean()
