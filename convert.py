import json
import os

# Проверь, что файл называется именно так!
input_file = 'dataset.jsonl' 
output_file = 'input.txt'
max_size_mb = 150 

def find_all_strings(obj):
    """Рекурсивно ищет все строки внутри JSON любого уровня вложенности"""
    strings = []
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        for v in obj.values():
            strings.extend(find_all_strings(v))
    elif isinstance(obj, list):
        for i in obj:
            strings.extend(find_all_strings(i))
    return strings

print(f"Пытаюсь прочитать {input_file}...")
count = 0

if not os.path.exists(input_file):
    print(f"ОШИБКА: Файл {input_file} не найден в папке!")
else:
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            try:
                line = line.strip()
                if not line: continue
                
                data = json.loads(line)
                all_texts = find_all_strings(data)
                
                # Собираем всё найденное в одну кучу
                clean_text = " ".join([t for t in all_texts if len(t) > 2])
                
                if clean_text:
                    f_out.write(clean_text + "\n\n###\n\n")
                    count += 1
                
                if count % 5000 == 0 and count > 0:
                    print(f"Успешно вытащил данные из {count} объектов...")

                if os.path.getsize(output_file) > max_size_mb * 1024 * 1024:
                    print("Лимит размера достигнут.")
                    break
            except Exception as e:
                continue

    print(f"--- ГОТОВО ---")
    print(f"Записано объектов: {count}")
    print(f"Итоговый размер input.txt: {os.path.getsize(output_file) / 1024 / 1024:.2f} МБ")
