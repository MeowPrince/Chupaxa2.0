import torch
import torch.nn as nn
import tiktoken
import os
import random

# --- НАСТРОЙКИ ПОД GTX 1080 (7GB/8GB VRAM) ---
FILE_PATH = 'input.txt'
SEQ_LENGTH = 32      # 64 токена ≈ 30-40 слов (хватит для контекста диалога)
BATCH_SIZE = 32     # Токены тяжелее букв, начнем со 128 (если мало — ставь 256)
EMBED_DIM = 128      # Размер векторного представления слов
HIDDEN_SIZE = 512    # Мощность LSTM
NUM_LAYERS = 2       # Глубина сети
LR = 0.0005          # Чуть ниже для стабильности на токенах
EPOCHS = 10000       # Твоя цель

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- 1. ТОКЕНИЗАЦИЯ (TIKTOKEN) ---
enc = tiktoken.get_encoding("cl100k_base") # Тот же, что в GPT-4

if not os.path.exists(FILE_PATH):
    print(f"Ошибка: Файл {FILE_PATH} не найден!")
    exit()

with open(FILE_PATH, 'r', encoding='utf-8') as f:
    text = f.read()

# Кодируем текст в токены
data_tokens = enc.encode(text)
vocab_size = enc.n_vocab 

print(f"--- ЗАПУСК НА УСТРОЙСТВЕ: {device} ---")
print(f"Загружено токенов: {len(data_tokens)}")
print(f"Размер словаря (Tiktoken): {vocab_size}")

# Превращаем в тензор
data_tensor = torch.tensor(data_tokens, dtype=torch.long).to(device)

def get_batch():
    ix = torch.randint(len(data_tensor) - SEQ_LENGTH, (BATCH_SIZE,))
    x = torch.stack([data_tensor[i:i+SEQ_LENGTH] for i in ix])
    y = torch.stack([data_tensor[i+1:i+SEQ_LENGTH+1] for i in ix])
    return x, y

# --- 2. МОДЕЛЬ (MiniGPT на LSTM) ---
class MiniGPT(nn.Module):
    def __init__(self, vocab_size):
        super(MiniGPT, self).__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM)
        self.lstm = nn.LSTM(EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS, batch_first=True)
        self.fc = nn.Linear(HIDDEN_SIZE, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.lstm(x, hidden)
        out = self.fc(out)
        return out, hidden

model = MiniGPT(vocab_size).to(device)

# --- 3. ЗАГРУЗКА ВЕСОВ ---
if os.path.exists('my_mini_ai.pth'):
    try:
        model.load_state_dict(torch.load('my_mini_ai.pth'))
        print("--- Нашел сохраненные веса! Продолжаем... ---")
    except:
        print("--- Старые веса не подходят (другой словарь). Начинаем с нуля! ---")

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

# --- 4. ГЕНЕРАЦИЯ ТЕКСТА ---

# Исправленный блок фильтрации (вне функций)
print("Фильтруем словарь...")
# Ограничиваем диапазон только до базовых токенов (100256)
base_vocab_size = 100256 
bad_tokens = []
for i in range(base_vocab_size):
    try:
        # Декодируем по одному, чтобы не уронить весь процесс при ошибке
        if "#" in enc.decode([i]):
            bad_tokens.append(i)
    except:
        continue
print(f"Заблокировано токенов с решетками: {len(bad_tokens)}")



def generate(model, start_str="", length=50):
    model.eval()
    with torch.no_grad():
        # Если start_str пустая, даем хотя бы пробел или спецсимвол
        tokens = enc.encode(start_str) if start_str else [enc._special_tokens['<|endoftext|>']]
        input_seq = torch.tensor([tokens], dtype=torch.long).to(device)
        hidden = None
        result_tokens = list(tokens)

        for _ in range(length):
            output, hidden = model(input_seq, hidden)
            last_logits = output[0, -1, :].clone() # Делаем копию, чтобы не портить градиенты

            # Блокируем сразу все найденные токены с решетками
            last_logits[bad_tokens] = -1e9 

            probs = torch.softmax(last_logits / 0.8, dim=-1).cpu().numpy()
            next_token = random.choices(range(vocab_size), weights=probs)[0]
            
            result_tokens.append(next_token)
            input_seq = torch.tensor([[next_token]], dtype=torch.long).to(device)

    return enc.decode(result_tokens)





# --- 5. ЦИКЛ ОБУЧЕНИЯ ---
print("Обучение началось. Твоя GTX 1080 снова в деле!")
for epoch in range(EPOCHS):
    model.train()
    x, y = get_batch()
    
    optimizer.zero_grad()
    output, _ = model(x)
    loss = criterion(output.view(-1, vocab_size), y.view(-1))
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Эпоха {epoch} | Ошибка (Loss): {loss.item():.4f}")
        sample = generate(model, start_str="Как ты думаешь?", length=50)
        print(f">>> {sample}")
        torch.save(model.state_dict(), 'my_mini_ai.pth')
        print("--- Контрольная точка сохранена! ---")
