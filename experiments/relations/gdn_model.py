"""Modern dense/gather implementation of the single-graph GDN demo architecture.

Adapted from d-ailin/GDN, commit9853899da860682669a134e4af315d036aab4eca.
Copyright (c) 2021 d-ailin; MIT license in GDN_LICENSE.
The port replaces PyG message passing, not the model's attention equations.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def glorot(tensor):
    # PyG's initializer uses the final two dimensions, including for attention.
    bound = math.sqrt(6 / (tensor.shape[-2] + tensor.shape[-1]))
    nn.init.uniform_(tensor, -bound, bound)


class GDN(nn.Module):
    def __init__(self, nodes=50, width=5, dim=64, topk=5):
        super().__init__()
        self.nodes, self.width, self.dim, self.topk = nodes, width, dim, topk
        self.embedding = nn.Embedding(nodes, dim)
        self.linear = nn.Linear(width, dim, bias=False)
        self.att_i = nn.Parameter(torch.empty(1, dim))
        self.att_j = nn.Parameter(torch.empty(1, dim))
        self.att_em_i = nn.Parameter(torch.zeros(1, dim))
        self.att_em_j = nn.Parameter(torch.zeros(1, dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.bn_graph = nn.BatchNorm1d(dim)
        self.bn_output = nn.BatchNorm1d(dim)
        self.dropout = nn.Dropout(.2)
        self.output = nn.Linear(dim, 1)
        nn.init.kaiming_uniform_(self.embedding.weight, a=math.sqrt(5))
        glorot(self.linear.weight)
        glorot(self.att_i)
        glorot(self.att_j)

    def graph(self):
        weight = self.embedding.weight.detach()
        norm = weight.norm(dim=-1)
        if not torch.isfinite(norm).all() or not (norm > 0).all():
            raise FloatingPointError('Invalid node-embedding norm')
        cosine = (weight @ weight.T) / (norm[:, None] * norm[None, :])
        top = torch.topk(cosine, self.topk, dim=-1).indices
        # Remove existing self loops, then append one self edge, as PyG does.
        own = torch.arange(self.nodes, device=weight.device)[:, None]
        neighbors = torch.cat((top, own), dim=1)
        valid = torch.cat((top != own, torch.ones_like(own, dtype=torch.bool)), dim=1)
        return neighbors, valid

    def forward(self, history, return_attention=False):
        assert history.shape[1:] == (self.nodes, self.width)
        x = self.linear(history.detach())
        embedding = self.embedding.weight
        neighbors, valid = self.graph()
        left = (x * self.att_i).sum(-1) + (embedding * self.att_em_i).sum(-1)
        right = (x * self.att_j).sum(-1) + (embedding * self.att_em_j).sum(-1)
        logits = F.leaky_relu(left[:, :, None] + right[:, neighbors], negative_slope=.2)
        alpha = logits.masked_fill(~valid, float('-inf')).softmax(-1)
        aggregated = (x[:, neighbors] * alpha[..., None]).sum(2) + self.bias
        out = F.relu(self.bn_graph(aggregated.reshape(-1, self.dim))).reshape_as(aggregated)
        out = out * embedding
        out = F.relu(self.bn_output(out.transpose(1, 2))).transpose(1, 2)
        prediction = self.output(self.dropout(out)).squeeze(-1)
        if return_attention:
            return prediction, (neighbors, valid, alpha)
        return prediction


def edgewise_reference(model, history):
    """Independent, deliberately slow edge-loop translation of the author code."""
    batch = history.shape[0]
    embedding = model.embedding.weight
    detached = embedding.detach()
    cosine = torch.stack([torch.stack([torch.dot(a, b) / (a.norm() * b.norm())
                                      for b in detached]) for a in detached])
    selected = torch.topk(cosine, model.topk, dim=-1).indices
    transformed = F.linear(history.detach(), model.linear.weight)
    records, weights = [], []
    for row in range(batch):
        nodes = []
        for target in range(model.nodes):
            sources = [int(j) for j in selected[target] if int(j) != target] + [target]
            logits = []
            for source in sources:
                key_i = torch.cat((transformed[row, target], embedding[target]))
                key_j = torch.cat((transformed[row, source], embedding[source]))
                att_i = torch.cat((model.att_i[0], model.att_em_i[0]))
                att_j = torch.cat((model.att_j[0], model.att_em_j[0]))
                logits.append(F.leaky_relu(torch.dot(key_i, att_i) + torch.dot(key_j, att_j), .2))
            alpha = torch.softmax(torch.stack(logits), dim=0)
            nodes.append(sum(transformed[row, source] * alpha[k]
                             for k, source in enumerate(sources)) + model.bias)
            weights.append((row, target, sources, alpha))
        records.append(torch.stack(nodes))
    aggregate = torch.stack(records)
    out = model.bn_graph(aggregate.reshape(-1, model.dim)).relu().reshape(batch, model.nodes, model.dim)
    out = out * embedding
    out = model.bn_output(out.permute(0, 2, 1)).relu().permute(0, 2, 1)
    return model.output(model.dropout(out)).squeeze(-1), weights


def check_port():
    import copy
    torch.manual_seed(2021)
    model = GDN(nodes=7, width=5, dim=8, topk=3).double().eval()
    # Nonzero embedding attention exercises terms initialized to zero in training.
    with torch.no_grad():
        model.att_em_i.normal_(std=.2)
        model.att_em_j.normal_(std=.2)
    reference = copy.deepcopy(model)
    history = torch.randn(2, 7, 5, dtype=torch.float64)
    actual, (neighbors, valid, attention) = model(history, return_attention=True)
    expected, edge_weights = edgewise_reference(reference, history)
    forward_error = float((actual - expected).abs().max().detach())
    attention_error = 0.
    for row, target, sources, alpha in edge_weights:
        assert neighbors[target][valid[target]].tolist() == sources
        attention_error = max(attention_error, float((attention[row, target, valid[target]] - alpha).abs().max().detach()))
    probe = torch.randn_like(actual)
    (actual * probe).sum().backward()
    (expected * probe).sum().backward()
    gradient_error = 0.
    for (name, parameter), (other_name, other) in zip(model.named_parameters(), reference.named_parameters()):
        assert name == other_name and parameter.grad is not None and other.grad is not None
        gradient_error = max(gradient_error, float((parameter.grad - other.grad).abs().max()))
    assert max(forward_error, attention_error, gradient_error) < 1e-11
    return {'forward_max_error': forward_error, 'attention_max_error': attention_error,
            'parameter_gradient_max_error': gradient_error, 'tolerance': 1e-11,
            'reference': 'independent edgewise float64 translation; not an official checkpoint replay'}
