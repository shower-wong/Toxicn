import os
import json

LEXICON_DIR = "ToxiCN/lexicon"
KG_DIR = "kg"

entities = set()
relations = set()
triples = []

for filename in os.listdir(LEXICON_DIR):

    if not filename.endswith(".json"):
        continue

    category = filename.replace(".json", "")
    relation = "belongs_to"

    relations.add(relation)
    entities.add(category)

    path = os.path.join(LEXICON_DIR, filename)

    with open(path, "r", encoding="utf-8") as f:
        words = json.load(f)

    for word in words:

        if isinstance(word, dict):
            word = word["word"]

        entities.add(word)
        triples.append((word, relation, category))


os.makedirs(KG_DIR, exist_ok=True)

with open(os.path.join(KG_DIR, "entities.txt"), "w", encoding="utf-8") as f:
    for e in sorted(entities):
        f.write(e + "\n")

with open(os.path.join(KG_DIR, "relations.txt"), "w", encoding="utf-8") as f:
    for r in sorted(relations):
        f.write(r + "\n")

with open(os.path.join(KG_DIR, "triples.txt"), "w", encoding="utf-8") as f:
    for h, r, t in triples:
        f.write(f"{h}\t{r}\t{t}\n")

entity2id = {}
for idx, e in enumerate(sorted(entities)):
    entity2id[e] = idx

relation2id = {}
for idx, r in enumerate(sorted(relations)):
    relation2id[r] = idx

with open(os.path.join(KG_DIR, "entity2id.txt"), "w", encoding="utf-8") as f:
    for k, v in entity2id.items():
        f.write(f"{k}\t{v}\n")

with open(os.path.join(KG_DIR, "relation2id.txt"), "w", encoding="utf-8") as f:
    for k, v in relation2id.items():
        f.write(f"{k}\t{v}\n")

print("=" * 60)
print("Knowledge Graph Build Finished!")
print("Entities :", len(entity2id))
print("Relations:", len(relation2id))
print("Triples  :", len(triples))
print("=" * 60)