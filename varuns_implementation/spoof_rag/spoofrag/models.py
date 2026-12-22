"""Models: detector pieces, hidden-state autoencoder, cross-attention branch, LoRA and in-context LoRA.

The frozen detector: wav2vec2-base, then a learned weighted average H of its 13 hidden states (199 frames x 768),
then attention pooling over frames, then an MLP (768-256-1) that gives the spoof logit.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from detector import load_detector


# ---------------------------------------------------------------- detector pieces

# Weighted average H of the detector's 13 hidden states, shape [B, 199, 768]
def frozen_features(det, wave):
    states = det.encoder(wave, output_hidden_states=True).hidden_states
    weights = det.layer_logits.softmax(0)[:, None, None, None]
    return (weights * torch.stack([s.float() for s in states])).sum(0)


# The detector's head (attention pooling, then MLP) applied to H
def classify_features(det, H):
    weights = det.attention(H).softmax(1)
    pooled = (weights * H).sum(1)
    return det.classifier(pooled).squeeze(1)


def nparams(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ---------------------------------------------------------------- hidden-state autoencoder

def time_mask(lengths, width):
    return torch.arange(width, device=lengths.device)[None, :] < lengths[:, None]


# Conv1d over time, LayerNorm over channels, GELU
class ConvBlock(nn.Module):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__()
        self.conv = nn.Conv1d(incoming, outgoing, 5, stride=stride, padding=2)
        self.norm = nn.LayerNorm(outgoing)

    def forward(self, x):
        x = self.conv(x).transpose(1, 2)
        return F.gelu(self.norm(x)).transpose(1, 2)


def ae_config(channels, decoder):
    return dict(input_dim=768, channels=list(channels), embedding_dim=128, decoder=decoder, encoder='hidden')


# Input: the detector's H. Encoder: three stride-2 ConvBlocks.
# Key: mean and std over time, then an MLP, normalised to a 128-d unit vector.
# The optional decoder reconstructs H (only used as a training loss).
class HiddenStateAutoencoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dims = [cfg['input_dim']] + cfg['channels']
        self.register_buffer('mean', torch.zeros(cfg['input_dim']))
        self.register_buffer('std', torch.ones(cfg['input_dim']))
        self.encoder = nn.ModuleList(ConvBlock(a, b, 2) for a, b in zip(dims, dims[1:]))
        self.has_decoder = cfg.get('decoder', True)
        if self.has_decoder:
            self.decoder = nn.ModuleList(ConvBlock(a, b) for a, b in zip(dims[:0:-1], dims[-2:0:-1]))
            self.output = nn.Conv1d(dims[1], dims[0], 5, padding=2)
        else:
            self.decoder = nn.ModuleList()
            self.output = None
        self.projection = nn.Sequential(nn.Linear(2 * dims[-1], 128), nn.GELU(), nn.Linear(128, cfg['embedding_dim']))

    # hidden: [B, T, 768], frames: number of valid frames per clip (padding is masked after every layer)
    def forward(self, hidden, frames, reconstruct=True):
        target = ((hidden.float() - self.mean) / self.std).transpose(1, 2)
        target = target * time_mask(frames, target.shape[-1])[:, None, :]

        x, lens = target, frames
        sizes = [(x.shape[-1], lens)]
        for layer in self.encoder:
            x = layer(x)
            lens = (lens + 1) // 2
            x = x * time_mask(lens, x.shape[-1])[:, None, :]
            sizes.append((x.shape[-1], lens))

        mean = x.sum(-1) / lens[:, None]
        variance = (x.square().sum(-1) / lens[:, None] - mean.square()).clamp_min(0)
        pooled = torch.cat([mean, (variance + 1e-6).sqrt()], 1)
        embedding = F.normalize(self.projection(pooled), dim=1)
        result = dict(embedding=embedding, tokens=x.transpose(1, 2), token_lengths=lens, target=target, frame_lengths=frames)

        if reconstruct and self.has_decoder:
            # upsample by repeating frames, mirroring the encoder
            for i, (width, out_lens) in enumerate(reversed(sizes[:-1])):
                x = x.repeat_interleave(2, dim=-1)[..., :width]
                x = x * time_mask(out_lens, width)[:, None, :]
                x = self.decoder[i](x) if i < len(self.decoder) else self.output(x)
                x = x * time_mask(out_lens, width)[:, None, :]
            result['reconstruction'] = x
        return result


# Mean squared error over valid frames, each clip weighted equally
def reconstruction_loss(result):
    target = result['target']
    mask = time_mask(result['frame_lengths'], target.shape[-1])[:, None, :]
    squared = (result['reconstruction'] - target).square() * mask
    return (squared.sum((1, 2)) / (result['frame_lengths'] * target.shape[1])).mean()


# Supervised contrastive loss: other clips of the same class (attack or bona fide) are positives
def supervised_contrastive_loss(embedding, labels, temperature=0.1):
    similarity = embedding @ embedding.T / temperature
    diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positives = (labels[:, None] == labels[None, :]) & ~diagonal
    denominator = torch.logsumexp(similarity.masked_fill(diagonal, -torch.inf), dim=1)
    log_prob = similarity - denominator[:, None]
    return -((log_prob * positives).sum(1) / positives.sum(1)).mean()


# AE width (same for all three blocks) whose parameter count is closest to the budget
def fit_ae(target, decoder):
    best = None
    for c in range(4, 400, 2):
        n = sum(p.numel() for p in HiddenStateAutoencoder(ae_config([c, c, c], decoder)).parameters())
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (c, n)
    return best


# ---------------------------------------------------------------- cross-attention branch

# Every frame of H attends to the memory tokens: H' = H + tanh(gate) * out(attention).
# The gate starts at 0, so training starts from the unchanged detector.
# (noise_norm is an old name, kept so saved checkpoints still load.)
class CrossAttention(nn.Module):
    def __init__(self, hidden=768, noise_dim=128, width=128, heads=4, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.width = width
        self.dropout = dropout
        self.query_norm = nn.LayerNorm(hidden)
        self.noise_norm = nn.LayerNorm(noise_dim)
        self.q = nn.Linear(hidden, width)
        self.k = nn.Linear(noise_dim, width)
        self.v = nn.Linear(noise_dim, width)
        self.out = nn.Linear(width, hidden)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, features, memory, valid):
        b, t, _ = features.shape
        memory = self.noise_norm(memory)

        def split_heads(x):
            return x.reshape(b, -1, self.heads, self.width // self.heads).transpose(1, 2)

        q = split_heads(self.q(self.query_norm(features)))
        k = split_heads(self.k(memory))
        v = split_heads(self.v(memory))
        dropout = self.dropout if self.training else 0.
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :], dropout_p=dropout)
        att = att.transpose(1, 2).reshape(b, t, self.width)
        return features + self.gate.tanh() * self.out(att)


# One memory token per retrieved clip: key, label and similarity to the query.
# diff=True adds a RAD-style term (neighbour key minus query key).
class Branch(nn.Module):
    def __init__(self, emb_dim, token, width, diff=False):
        super().__init__()
        self.proj = nn.Linear(emb_dim, token)
        self.label = nn.Embedding(2, token)
        self.sim = nn.Linear(1, token)
        self.dproj = nn.Linear(emb_dim, token) if diff else None
        self.attn = CrossAttention(hidden=768, noise_dim=token, width=width, heads=4, dropout=0.1)

    # h: H of the queries, e: neighbour keys, y: neighbour labels, s: similarities, eq: query keys
    def forward(self, h, e, y, s, eq=None):
        mem = self.proj(e) + self.label(y) + self.sim(s[..., None])
        if self.dproj is not None:
            mem = mem + self.dproj(e - eq[:, None])
        valid = torch.ones(mem.shape[:2], dtype=torch.bool, device=h.device)
        return self.attn(h, mem, valid)


# (token width, attention width, parameters) closest to the budget
def fit_branch(target, emb_dim, diff=False):
    best = None
    for t in [16, 24, 32, 48, 64, 96, 128, 192, 256, 384]:
        for w in range(16, 1025, 8):
            n = nparams(Branch(emb_dim, t, w, diff))
            if best is None or abs(n - target) < abs(best[2] - target):
                best = (t, w, n)
    return best


# ---------------------------------------------------------------- LoRA

# W x + (alpha / r) * B A x. B starts at zero, so the layer starts unchanged.
class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout=0.1):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.scaling = float(alpha) / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        update = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return self.base(x) + self.scaling * update


# Detector with LoRA on q, k, v and out of all 12 layers (alpha = 2r). Only the adapters train.
def lora_model(rank):
    m = load_detector('cuda')[0]
    m.requires_grad_(False)
    for layer in m.encoder.encoder.layers:
        for name in ['q_proj', 'k_proj', 'v_proj', 'out_proj']:
            setattr(layer.attention, name, LoRALinear(getattr(layer.attention, name), rank, 2 * rank, 0.1))
    return m.cuda()


# Train mode for the adapters only. wav2vec2's own dropout, LayerDrop and SpecAugment stay off
def train_mode(model):
    model.train()
    model.encoder.eval()
    for module in model.encoder.modules():
        if isinstance(module, LoRALinear):
            module.train()


# ---------------------------------------------------------------- in-context LoRA

# Each retrieved clip becomes one extra transformer token (key + label + similarity).
# bias: learned attention bias on these tokens, one per layer and head.
class Context(nn.Module):
    def __init__(self, emb_dim, layers=12, heads=12, init_bias=-5.):
        super().__init__()
        self.proj = nn.Linear(emb_dim, 768)
        self.label = nn.Embedding(2, 768)
        self.sim = nn.Linear(1, 768)
        self.norm = nn.LayerNorm(768)
        self.bias = nn.Parameter(torch.full((layers, heads), init_bias))

    def tokens(self, e, y, s):
        return self.norm(self.proj(e) + self.label(y) + self.sim(s[..., None]))


# One wav2vec2 layer written out, so a bias can be added to the attention scores of the last k tokens
def layer_forward(layer, x, bias=None, k=0):
    a = layer.attention
    B, L, C = x.shape
    nh = a.num_heads
    hd = C // nh
    q, kk, v = (p(x).view(B, L, nh, hd).transpose(1, 2) for p in (a.q_proj, a.k_proj, a.v_proj))
    scores = (q @ kk.transpose(-1, -2)) * hd ** -0.5
    if bias is not None and k:
        add = torch.cat([torch.zeros(nh, L - k, device=x.device), bias[:, None].expand(nh, k)], 1)
        scores = scores + add[None, :, None, :]
    out = a.out_proj((scores.softmax(-1) @ v).transpose(1, 2).reshape(B, L, C))
    x = layer.layer_norm(x + layer.dropout(out))
    return layer.final_layer_norm(x + layer.feed_forward(x))


# Detector forward pass from audio. With ctx, the context tokens are appended after the positional
# convolution and removed again before the layer average.
def context_forward(det, wave, ctx_module=None, ctx=None):
    w2v = det.encoder
    enc = w2v.encoder
    h, _ = w2v.feature_projection(w2v.feature_extractor(wave).transpose(1, 2))
    h = enc.dropout(enc.layer_norm(h + enc.pos_conv_embed(h)))
    T = h.shape[1]
    states = [h]
    k = 0
    if ctx is not None:
        c = ctx_module.tokens(*ctx)
        k = c.shape[1]
        h = torch.cat([h, c], 1)
    for i, layer in enumerate(enc.layers):
        h = layer_forward(layer, h, ctx_module.bias[i] if k else None, k)
        states.append(h[:, :T])   # keep only the audio frames
    weights = det.layer_logits.softmax(0)[:, None, None, None]
    mixed = (weights * torch.stack(states)).sum(0)
    return classify_features(det, mixed)
