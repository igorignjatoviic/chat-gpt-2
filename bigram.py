import torch
import torch.nn as nn
import torch.nn.functional as f
from torch import Tensor


class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx: Tensor, targets: Tensor=None):
        logits = self.token_embedding_table(idx)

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
            logits, loss = self(idx) # calling forward function on idx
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