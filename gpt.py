import torch
import torch.nn as nn
import torch.nn.functional as f
from torch import Tensor


N_EMBD = 32
BLOCK_SIZE = 8
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DROPOUT = 0.2


class Head(nn.Module):

    def __init__(self, head_size: int) -> None:
        super().__init__()
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: Tensor):
        b, t, c = x.shape
        k = self.key(x)
        q = self.query(x)

        # scaled dot-product attention
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5
        wei = wei.masked_fill(self.tril[:t, :t] == 0, float('-inf'))
        wei = f.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads: int, head_size: int) -> None:
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(N_EMBD, N_EMBD)

    def forward(self, x: Tensor):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return out

class FeedForward(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD),
            nn.ReLU(),
            nn.Linear(4 * N_EMBD, N_EMBD)
        )

    def forward(self, x: Tensor):
        return self.net(x)


class Block(nn.Module):

    def __init__(self, n_head) -> None:
        super().__init__()
        head_size = N_EMBD // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.ln2 = nn.LayerNorm(N_EMBD)

    def forward(self, x: Tensor):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, N_EMBD)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)
        self.blocks = nn.Sequential(
            Block(4), Block(4), Block(4)
        )

    def forward(self, idx: Tensor, targets: Tensor=None):
        b, t = idx.shape

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(t, device=DEVICE))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None # in case targets is not initialized there's no loss
        else:
            # idx and targets are both b * t
            b, t, c = logits.shape # size of batch, times(block size), channels(num of distinct chars)

            # converting idx matrix into (batch*block) * channels matrix
            # for more adaptive error calculation
            logits = logits.view(b * t, c)
            targets = targets.view(b * t) # turning targets into one-dimensional matrix
            loss = f.cross_entropy(logits, targets) # negative logarithmic likely loss

        return logits, loss

    def generate(self, idx: Tensor, max_new_tokens: int) -> Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_cond) # calling forward function on idx
            # taking every last character
            # we want to see what comes next after whole sequence
            logits = logits[:, -1, :]

            # turning time into probability of appearing of exact char
            probs = f.softmax(logits, dim=-1)
            # taking very best probability of every last char
            idx_next = torch.multinomial(probs, num_samples=1) # (b, 1)
            # concatenating of biggest probability with idx
            idx = torch.cat((idx, idx_next), dim=1)

        return idx