FILE_NAME = 'data/tiny_shakespeare.txt'
BATCH_SIZE = 64 # num of independent sequences processed parallel
BLOCK_SIZE = 256 # max length of context for prediction


def get_input_info(file_name: str) -> tuple[list[str], int]:
    with open(file_name, 'r', encoding='utf-8') as f:
        text = f.read()

    chars = sorted(list(set(text)))

    return chars, len(chars)

def get_encoder(chars: list[str]) -> dict[str, int]:
    return {ch:i for i, ch in enumerate(chars)}

def get_decoder(chars: list[str]) -> dict[int, str]:
    return {i:ch for i, ch in enumerate(chars)}

def encode(mapper: dict[str, int], s: str) -> list[int]:
    return [mapper[ch] for ch in s]

def decode(mapper: dict[int, str], nums: list[int]) -> str:
    return ''.join([mapper[num] for num in nums])

if __name__ == "__main__":
    # initialization
    char_arr, size = get_input_info(FILE_NAME)
    encoder, decoder = get_encoder(char_arr), get_decoder(char_arr)
