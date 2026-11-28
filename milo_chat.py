
import torch
from model import GPT
from tokenizer import CharTokenizer

# Configuration
CHECKPOINT_PATH = "checkpoints/milo/milo_model.pt"
TOKENIZER_PATH = "data/conversations/chat_tokenizer.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load tokenizer
tokenizer = CharTokenizer(vocab_file=TOKENIZER_PATH)

# Load trained Milo model
model, config = GPT.load(CHECKPOINT_PATH, device=DEVICE)

# print("\n================================")
print("          MILO AI")
print("================================")
print("Model loaded successfully!")
print(f"Device: {DEVICE}")
print("Type 'exit' to quit.")
print("================================\n")

# Conversation history
history = ""

while True:
    user_input = input("You: ").strip()

    if user_input.lower() in ["exit", "quit"]:
        print("Milo: Goodbye!")
        break

    if not user_input:
        continue

    # Add user message
    history += f"User: {user_input}\nANTON:"

    # Encode conversation
    input_ids = tokenizer.encode(history)

    # Convert to tensor
    context = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=DEVICE
    )

    # Generate response
    with torch.no_grad():
        output = model.generate(
            context,
            max_new_tokens=200,
            temperature=0.8,
            top_k=20
        )

    # Decode generated text
    generated_text = tokenizer.decode(
        output[0].tolist()
    )

    # Extract Milo's response
    response = generated_text[len(history):]

    # Stop at next conversation turn if generated
    response = response.split("\nUser:")[0].strip()

    print(f"Milo: {response}\n")

    # Update history
    history += f" {response}\n"

    # Keep context within model limits
    history = history[-2000:]
