import torch
from torch import Tensor

from bigram import BigramLanguageModel
from gpt import GPTLanguageModel

FILE_NAME = 'data/tiny_shakespeare.txt'
BATCH_SIZE = 32 # num of independent sequences processed parallel
BLOCK_SIZE = 8 # max length of context for prediction
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
LEARNING_RATE = 1e-3
EVAL_ITERS = 200
MAX_ITERS = 5000
EVAL_INTERVAL = 500

torch.manual_seed(1337)


def get_input_info(file_name: str) -> tuple[list[str], int]:
    with open(file_name, 'r', encoding='utf-8') as f:
        text = f.read()

    chars = sorted(list(set(text)))

    return chars, len(chars), text


def get_encoder(chars: list[str]) -> dict[str, int]:
    return {ch:i for i, ch in enumerate(chars)}


def get_decoder(chars: list[str]) -> dict[int, str]:
    return {i:ch for i, ch in enumerate(chars)}


def encode(mapper: dict[str, int], s: str) -> list[int]:
    return [mapper[ch] for ch in s]


def decode(mapper: dict[int, str], nums: list[int]) -> str:
    return ''.join([mapper[num] for num in nums])


def get_data(nums: list[int]) -> tuple[Tensor, Tensor]: # returns trained and val data
    data = torch.tensor(nums, dtype=torch.long)
    n = int(0.9*len(data))
    train = torch.tensor(nums[:n], dtype=torch.long)
    val = torch.tensor(nums[n:], dtype=torch.long)

    return train, val


def get_batch(data: Tensor) -> tuple[Tensor, Tensor]:
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([data[i:i+BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i+1:i+BLOCK_SIZE+1] for i in ix])
    x, y = x.to(DEVICE), y.to(DEVICE)

    return x, y


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()

    for split, data in [('train', train_data), ('val', val_data)]:
        losses = torch.zeros(EVAL_ITERS)

        for k in range(EVAL_ITERS):
            X, Y = get_batch(data)
            logits, loss = model(X, Y)
            losses[k] = loss.item()

        out[split] = losses.mean().item()

    model.train()
    return out


def bigram_example():
    # initialization
    char_arr, size, text = get_input_info(FILE_NAME)

    encoder, decoder = get_encoder(char_arr), get_decoder(char_arr)

    train_data, val_data = get_data(encode(encoder, text[:1000]))

    x, y = get_batch(train_data)

    # Bigram Language Model neural network
    model = BigramLanguageModel(size)
    logits, loss = model(x, y)

    # we are expecting loss to be around -ln(1/size)
    # in out case target loss will be around 4.174
    # print(loss)
    # result that we have now is 4.3710

    # print(decode(decoder, model.generate(idx=torch.zeros((1, 1), dtype=torch.long),
    #                                      max_new_tokens=100)[0].tolist()))
    # output:
    # lfJeukRuaRJKXAYtXzfJ:HEPiu--sDioi;ILCo3pHNTmDwJsfheKRxZCFs
    # lZJ XQc?:s:HEzEnXalEPklcPU cL'DpdLCafBheH
    # Time: 0.02199530601501465
    # batch size: 4

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for steps in range(10000):
        x, y = get_batch(train_data)

        logits, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print(decode(decoder, model.generate(idx=torch.zeros((1, 1), dtype=torch.long),
                                         max_new_tokens=100)[0].tolist()))


if __name__ == "__main__":
    # initialization
    char_arr, size, text = get_input_info(FILE_NAME)

    encoder, decoder = get_encoder(char_arr), get_decoder(char_arr)

    train_data, val_data = get_data(encode(encoder, text[:2000]))

    x, y = get_batch(train_data)

    # gpt model example
    model = GPTLanguageModel(size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for iter in range(MAX_ITERS):

        if iter % EVAL_INTERVAL == 0 or iter == MAX_ITERS - 1:
            losses = estimate_loss()
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        x, y = get_batch(train_data)

        logits, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print(decode(decoder, model.generate(idx=torch.zeros((1, 1), dtype=torch.long,
                                            device=DEVICE),max_new_tokens=500)[0].tolist()))