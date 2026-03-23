import torch
import torch.nn as nn
import tiktoken
import random
import os

# --- КОНФИГУРАЦИЯ (Должна строго совпадать с обучением) ---
embed_size = 128
hidden_size = 512
num_layers = 2
vocab_size = 100277
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Название твоего файла
MODEL_FILE = "my_mini_ai.pth" 

# --- ОПРЕДЕЛЕНИЕ МОДЕЛИ ---
class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers):
        super(LSTMModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden):
        x = self.embedding(x)
        out, hidden = self.lstm(x, hidden)
        out = self.fc(out)
        return out, hidden

# --- ЗАГРУЗКА ---
print(f"[{device}] Загрузка токенизатора и модели...")
enc = tiktoken.get_encoding("cl100k_base")
model = LSTMModel(vocab_size, embed_size, hidden_size, num_layers).to(device)

# Проверяем наличие файла перед загрузкой
if os.path.exists(MODEL_FILE):
    # map_location=device — это критически важно для Docker!
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
    print(f"Успех! Веса из '{MODEL_FILE}' загружены.")
else:
    print(f"ОШИБКА: Файл {MODEL_FILE} не найден в текущей папке.")
    print(f"Доступные файлы: {os.listdir('.')}")
    exit()

model.eval()

# --- ФИЛЬТРАЦИЯ РЕШЕТОК ---
# Чтобы бот не спамил символами из Tiktoken
base_vocab_size = 100256 
bad_tokens = [i for i in range(base_vocab_size) if "#" in enc.decode_single_token_bytes(i).decode('utf-8', errors='ignore')]

# --- ФУНКЦИЯ ГЕНЕРАЦИИ ---
def generate_response(start_str, length=60, temperature=0.7):
    tokens = enc.encode(start_str)
    input_seq = torch.tensor([tokens], dtype=torch.long).to(device)
    hidden = None
    result_tokens = list(tokens)

    with torch.no_grad():
        for _ in range(length):
            output, hidden = model(input_seq, hidden)
            last_logits = output[0, -1, :].clone()

            # Фильтруем "плохие" токены
            last_logits[bad_tokens] = -1e9 

            # Применяем температуру
            probs = torch.softmax(last_logits / temperature, dim=-1).cpu().numpy()
            next_token = random.choices(range(vocab_size), weights=probs)[0]
            
            result_tokens.append(next_token)
            input_seq = torch.tensor([[next_token]], dtype=torch.long).to(device)

    return enc.decode(result_tokens)

# --- ИНТЕРФЕЙС ---
print("\n=== ( 'exit' для выхода) ===")
while True:
    user_input = input("\nВы: ")
    if user_input.lower() in ["exit", "выход", "quit"]:
        break
    
    # Можно менять температуру прямо тут (0.1 - робот, 1.0 - безумец)
    answer = generate_response(user_input, length=80, temperature=0.7)
    print(f"Бот: {answer}")