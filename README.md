# MILO
### A Small GPT-Style Language Model Built from Scratch

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Status](https://img.shields.io/badge/Status-Experimental-orange)
![License](https://img.shields.io/badge/License-MIT-green)

**MILO is an experimental decoder-only Transformer language model developed using Python and PyTorch.** The project explores how language models work by implementing tokenization, Transformer architecture, training, and text generation from the ground up, without relying on pretrained model weights.

The long-term goal is to develop a lightweight AI assistant that can run locally and work offline, making AI experimentation more accessible to students.

> **Current status:** MILO is under active development. It is a learning and research project, not yet a general-purpose conversational AI system.

---

## Table of Contents

- [Project Overview](#project-overview)                         - [Objectives](#objectives)
- [Architecture](#architecture)                                 - [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)                       - [Model Development](#model-development)
- [Getting Started](#getting-started)                           - [Training MILO v0.3](#training-milo-v03)
- [Running the Chat Interface](#running-the-chat-interface)     - [Experiments](#experiments)
- [Current Limitations](#current-limitations)                   - [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)                         - [License](#license)

---

## Project Overview

MILO explores the development of a small GPT-style language model trained from randomly initialized parameters.

Rather than downloading an existing pretrained language model, the project focuses on understanding and implementing the underlying process:

1. Preparing and tokenizing text data.
2. Building a decoder-only Transformer.
3. Training the model through next-token prediction.
4. Evaluating training and validation loss.
5. Generating text using the trained model.
6. Experimenting with memorization, overfitting, and generalization.

The project currently contains multiple development stages, including character-level tokenization, byte-level BPE tokenization, and controlled training experiments.

## Objectives

- Build a GPT-style language model from scratch.
- Understand Transformer architecture and next-token prediction.
- Experiment with different tokenization approaches.
- Study how training data and model configuration affect performance.
- Develop a lightweight model that can eventually operate offline.
- Explore deployment on local machines and potentially across local networks.

## Architecture

MILO uses a decoder-only Transformer architecture.

### High-level architecture

```text
             Input Text
                 |
                 v
             Tokenizer
                 |
                 v
           Token Embedding
                 +
          Positional Embedding
                 |
                 v
        Transformer Blocks
                 |
          +------+------+
          |             |
          v             v
     Causal Self     Feed-Forward
      Attention        Network
          |             |
          +------+------+
                 |
           Residual Connections
                 |
                 v
           Final LayerNorm
                 |
                 v
          Language Model Head
                 |
                 v
          Next-Token Prediction
                 |
                 v
           Generated Text
```

### Main components

| Component | Purpose |
|---|---|
| Token Embedding | Converts token IDs into vector representations. |
| Positional Embedding | Provides information about token positions. |
| Causal Self-Attention | Allows each token to attend to previous tokens. |
| Feed-Forward Network | Processes token representations through an MLP. |
| Layer Normalization | Normalizes intermediate representations. |
| Residual Connections | Preserve information across Transformer blocks. |
| Language Model Head | Produces scores for the next token. |

The model is trained using next-token prediction with cross-entropy loss.

## Technology Stack

| Technology | Usage |
|---|---|
| Python | Main programming language |
| PyTorch | Model architecture and training |
| NumPy | Dataset processing |
| Byte-level BPE | MILO v0.3 tokenization |
| Git and GitHub | Version control and project hosting |

## Project Structure

```text
MILO/
│
├── data/
│   └── conversations/
│       ├── prepare_chat_data.py
│       └── prepare_milo_v03.py
│
├── model.py
├── config.py
├── tokenizer.py
├── tokenizer_bpe.py
│
├── milo_train.py
├── milo_chat.py
│
├── milo_v03_train.py
├── milo_v03_chat.py
│
├── milo_demo_train.py
├── milo_demo_chat.py
├── milo_memorization_test.py
│
├── train.py
├── generate.py
├── app.py
│
├── requirements.txt
├── LICENSE
└── README.md
```

**Note:** The repository also retains files from the original MiniGPT foundation. The MILO-specific scripts provide separate training and inference workflows.

Training datasets, generated tokenizers, binary data files, checkpoints, and experiment outputs are excluded from version control.

## Model Development

### Development stages

| Version / Experiment | Description |
|---|---|
| v0.1 | Initial character-level language model. |
| v0.2 | Conversational training experiments using character-level tokenization. |
| v0.3 | Byte-level BPE tokenizer and a separate GPT training pipeline. |
| Memorization experiment | Tests whether a freshly initialized model can learn and reproduce a controlled sequence. |
| Factual Q&A demonstration | Tests answer-only training on a small collection of factual questions. |

### MILO v0.3 configuration

The current v0.3 training script uses the TINY GPT configuration with the following settings:

| Setting | Value |
|---|---:|
| Transformer layers | 4 |
| Attention heads | 4 |
| Embedding dimension | 128 |
| Context length | 128 tokens |
| Vocabulary size | 512 (default preparation setting) |
| Batch size | 16 |
| Training steps | 1,000 (default) |
| Learning rate | 0.0003 |
| Optimizer | AdamW |
| Initialization | Random |

The model has approximately 873,216 parameters with the recorded 512-token vocabulary configuration.

These are experimental settings, not performance guarantees.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/akash-kumar-0Q/MILO.git
cd MILO
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with your CUDA environment. Refer to the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

### 4. Prepare your training dataset

The conversation dataset is intentionally not included in this repository.

Create:

```text
data/conversations/conversations.txt
```

Use conversation blocks separated by blank lines. The current preparation scripts expect the `User:` and `ANTON:` labels.

Example:

```text
User: What is Python?
ANTON: Python is a programming language.

User: What is a variable?
ANTON: A variable is a named location used to store a value.
```

You can replace these examples with your own appropriately licensed training data.

## Training MILO v0.3

First, prepare the dataset and tokenizer:

```bash
python data/conversations/prepare_milo_v03.py
```

This creates:

- `chat_v03_train.bin`
- `chat_v03_val.bin`
- `milo_v03_bpe_tokenizer.json`

These generated files remain local and are not committed to Git.

Next, train the model:

```bash
python milo_v03_train.py
```

The training script:

1. Loads the prepared training and validation data.
2. Loads the byte-level BPE tokenizer.
3. Initializes a new GPT model with random weights.
4. Trains using AdamW and next-token prediction.
5. Evaluates training and validation loss.
6. Saves the best validation checkpoint.

The default checkpoint location is:

```text
checkpoints/milo/milo_v03_bpe.pt
```

The script protects an existing checkpoint from accidental overwriting.

## Running the Chat Interface

After successful training:

```bash
python milo_v03_chat.py
```

The chat interface loads the v0.3 checkpoint and its matching tokenizer.

Type a message and the model will generate a response.

Use `exit` or `quit` to close the interface.

**Important:** The model's generated responses may be repetitive, inaccurate, or incoherent. The current small training corpus does not establish general language understanding.

## Experiments

The repository includes separate experiments to investigate model behaviour.

### 1. Controlled memorization

`milo_memorization_test.py`

Tests whether a randomly initialized model can learn and reproduce a fixed training sequence.

### 2. Factual Q&A demonstration

`milo_demo_train.py` and `milo_demo_chat.py`

Explore answer-only training on a small set of factual questions.

These experiments demonstrate learning on controlled examples. Exact reproduction of training examples should not be confused with generalization to unseen questions.

## Current Limitations

MILO is still an early-stage experimental model.

Known limitations include:

- Small training corpus and limited vocabulary.
- Limited conversational ability.
- Weak generalization to unseen questions.
- Risk of memorizing training examples.
- No established benchmark demonstrating broad language understanding.
- No production-ready desktop application or web deployment.
- No completed intranet or internet deployment configuration.
- No established latency or memory benchmark for a final product.

The current model should be treated as an educational and experimental system, not a replacement for larger language models.

## Roadmap

### Current development

- [x] Initial GPT-style Transformer implementation.
- [x] Character-level tokenizer.
- [x] Conversational training pipeline.
- [x] Byte-level BPE tokenizer.
- [x] Separate v0.3 training and chat scripts.
- [x] Controlled memorization experiment.
- [x] Factual Q&A training experiment.
- [ ] Expand and improve training data.
- [ ] Improve conversational consistency.
- [ ] Evaluate on unseen examples.

### Future development

- [ ] Improve model architecture and training efficiency.
- [ ] Study the effect of training data scale.
- [ ] Build a usable offline AI application.
- [ ] Measure inference latency and memory requirements.
- [ ] Explore local network deployment.
- [ ] Investigate optional internet-connected capabilities.
- [ ] Develop a configurable software interface for students.

Future features are planned research directions and are not yet implemented.

## Acknowledgements

MILO's repository retains the original MiniGPT codebase and development history by [Akhil Karthik](https://github.com/akhilkarthik).

This project builds upon that starting point through separate MILO training pipelines, tokenizer experiments, and additional development work.

The original MIT license and attribution are retained in the repository.

## License

This project is distributed under the MIT License. See the [LICENSE](LICENSE) file for details.
