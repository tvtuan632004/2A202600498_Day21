import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb = json.load(open('Lab21_LoRA_Finetuning_Gemma2.ipynb', 'r', encoding='utf-8'))

for i, c in enumerate(nb['cells']):
    if c.get('outputs'):
        texts = []
        for o in c['outputs']:
            if 'text' in o:
                texts.extend(o['text'])
        if texts:
            combined = ''.join(texts)
            if combined.strip():
                print(f"=== Cell {i} ===")
                print(combined[:1200])
                print()
