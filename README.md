# GPT From Scratch

A GPT-style language model implemented from scratch using **Python and PyTorch**, following Andrej Karpathy's tutorial *Let's build GPT: from scratch, in code, spelled out.*

The goal of this project is to understand the fundamental concepts behind Large Language Models (LLMs) by implementing a simplified Generatively Pretrained Transformer (GPT) and training it on the Tiny Shakespeare dataset.

## Overview

The project progressively builds a language model, starting with a simple Bigram Language Model and gradually introducing the core components of the Transformer architecture.

The final model is a character-level, decoder-only Transformer capable of generating Shakespeare-like text based on patterns learned during training.

## Features

- **Character-level Tokenization** – Encoding text into integer representations and decoding generated tokens back into text.
- **Training and Validation Split** – Separating the dataset to monitor model performance.
- **Batch Generation** – Preparing batches of input sequences and corresponding targets for training.
- **Bigram Language Model** – Implementing a simple baseline model for next-character prediction.
- **Self-Attention** – Implementing causal self-attention using query, key, and value representations.
- **Multi-Head Attention** – Running multiple attention heads in parallel to capture different relationships between tokens.
- **Positional Embeddings** – Providing positional information to token embeddings.
- **Feed-Forward Networks** – Processing token representations after attention.
- **Residual Connections** – Improving information flow through the network.
- **Layer Normalization** – Stabilizing training.
- **Dropout** – Reducing overfitting.
- **Text Generation** – Autoregressively generating new text one character at a time.

## Model Architecture

The final architecture consists of the following components:

1. Token Embedding
2. Positional Embedding
3. Multiple Transformer Blocks:
   - Multi-Head Causal Self-Attention
   - Feed-Forward Network
   - Residual Connections
   - Layer Normalization
   - Dropout
4. Final Layer Normalization
5. Linear Language Modeling Head

The model uses causal self-attention, meaning that each token can only attend to previous tokens and itself, preventing access to future information.

## Dataset

The model is trained on the **Tiny Shakespeare** dataset, a collection of Shakespeare's works combined into a single text file.

Since this is a character-level language model, the vocabulary consists of individual characters rather than words or subword tokens.

The model learns character sequences and attempts to generate new text that resembles the style and structure of Shakespeare's writing.

## Technologies

- Python
- PyTorch
- NumPy

## Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

Clone the repository:

```bash
git clone <repository-url>
cd <repository-name>
```

Install the required dependencies:

```bash
pip install torch numpy
```

### Running the Project

Run the training script:

```bash
python main.py
```

After training, the model can generate new text based on the learned patterns in the Tiny Shakespeare dataset.

*Note: The exact execution command depends on the entry-point script used in the project.*

## Learning Resources

This project was implemented by following the tutorial:

**Andrej Karpathy – Let's build GPT: from scratch, in code, spelled out.**

[Watch the full tutorial on YouTube](https://www.youtube.com/watch?v=kCc8FmEb1nY)

The tutorial explores the original Transformer architecture, self-attention, language modeling, and the fundamentals behind GPT models.

## Acknowledgements

Special thanks to [Andrej Karpathy](https://github.com/karpathy) for the excellent educational tutorial and for making the inner workings of GPT models easier to understand through a practical implementation.
