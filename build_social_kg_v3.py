import argparse
import json
import os
import re
from collections import Counter, defaultdict


SOCIAL_RULES = {
    "region": {
        "relation": "belongs_to_region",
        "attributes": ["地域身份", "地域刻板印象", "地域歧视"],
    },
    "racism": {
        "relation": "belongs_to_race",
        "attributes": ["种族身份", "种族刻板印象", "种族歧视"],
    },
    "sexism": {
        "relation": "belongs_to_gender",
        "attributes": ["性别身份", "性别刻板印象", "性别歧视"],
    },
    "LGBT": {
        "relation": "belongs_to_sexual_minority",
        "attributes": ["性少数身份", "性少数刻板印象", "性少数歧视"],
    },
    "general": {
        "relation": "belongs_to_general_toxicity",
        "attributes": ["一般攻击", "侮辱表达", "贬损表达"],
    },
}


CATEGORY_ALIASES = {
    "地域身份": ["地区身份", "籍贯身份"],
    "地域歧视": ["地图炮", "地域黑"],
    "种族身份": ["族裔身份", "肤色身份"],
    "种族歧视": ["种族攻击", "肤色歧视"],
    "性别身份": ["男性身份", "女性身份"],
    "性别歧视": ["厌女", "厌男"],
    "性少数身份": ["LGBT身份", "同性恋身份"],
    "性少数歧视": ["恐同", "反同"],
    "一般攻击": ["人身攻击", "辱骂"],
    "侮辱表达": ["侮辱", "谩骂"],
    "贬损表达": ["贬低", "污名化"],
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_entity(text):
    text = str(text).strip()
    text = re.sub(r"\s+", "", text)
    return text


def is_valid_lexical_entity(text):
    """Keep lexical items and reject JSON ids / overly broad tokens."""
    if not text or text.isdigit() or len(text) < 2:
        return False
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z]", text))


def extract_entities(lexicon_dir):
    entities = {}

    for filename in [
        "general.json",
        "LGBT.json",
        "racism.json",
        "region.json",
        "sexism.json",
    ]:
        category = os.path.splitext(filename)[0]
        path = os.path.join(lexicon_dir, filename)
        data = load_json(path)

        for key, value in data.items():
            # ToxiCN lexicon keys are record ids, not lexical entities.
            candidates = []
            if isinstance(value, str):
                candidates.append(value)
            elif isinstance(value, list):
                candidates.extend(value)

            for candidate in candidates:
                entity = normalize_entity(candidate)
                if not is_valid_lexical_entity(entity):
                    continue

                entities.setdefault(entity, set()).add(category)

    return entities


def count_entity_frequency(data_paths, entities):
    frequency = Counter()

    sorted_entities = sorted(
        entities,
        key=lambda x: (-len(x), x),
    )

    for path in data_paths:
        data = load_json(path)

        for row in data:
            text = str(row.get("content", ""))

            for entity in sorted_entities:
                if entity in text:
                    frequency[entity] += 1

    return frequency


def build_graph(entities, frequency):
    triples = set()
    report_entities = {}

    for entity, categories in entities.items():
        entity_info = {
            "categories": sorted(categories),
            "frequency": int(frequency.get(entity, 0)),
            "attributes": [],
        }

        for category in sorted(categories):
            rule = SOCIAL_RULES.get(category)
            if rule is None:
                continue

            category_node = "类别:" + category
            triples.add((entity, rule["relation"], category_node))

            for attribute in rule["attributes"]:
                attribute_node = "属性:" + attribute
                triples.add((entity, "has_social_attribute", attribute_node))
                triples.add(
                    (
                        category_node,
                        "contains_social_attribute",
                        attribute_node,
                    )
                )

                entity_info["attributes"].append(attribute)

                for alias in CATEGORY_ALIASES.get(attribute, []):
                    alias_node = "属性:" + alias
                    triples.add(
                        (
                            attribute_node,
                            "has_alias",
                            alias_node,
                        )
                    )

        report_entities[entity] = entity_info

    return sorted(triples), report_entities


def save_outputs(output_dir, triples, entity_info):
    os.makedirs(output_dir, exist_ok=True)

    entity_names = set()

    for h, _, t in triples:
        entity_names.add(h)
        entity_names.add(t)

    entity_names = sorted(entity_names)

    entity2id = {
        entity: idx
        for idx, entity in enumerate(entity_names, start=1)
    }

    with open(
        os.path.join(output_dir, "social_triples_v3.txt"),
        "w",
        encoding="utf-8",
    ) as f:
        for h, r, t in triples:
            f.write(f"{h}\t{r}\t{t}\n")

    with open(
        os.path.join(output_dir, "entity2id_v3.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            entity2id,
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(
        os.path.join(output_dir, "social_lexicon_v3.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            entity_info,
            f,
            ensure_ascii=False,
            indent=2,
        )

    report = {
        "entity_count": len(entity2id),
        "triple_count": len(triples),
        "source_entity_count": len(entity_info),
        "max_entity_id": max(entity2id.values(), default=0),
    }

    with open(
        os.path.join(output_dir, "social_kg_report_v3.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("=" * 60)
    print("V3 knowledge graph built.")
    print("实体数量:", report["entity_count"])
    print("原始词典实体:", report["source_entity_count"])
    print("三元组数量:", report["triple_count"])
    print("最大实体ID:", report["max_entity_id"])
    print("输出目录:", output_dir)
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        required=True,
    )
    parser.add_argument(
        "--test",
        required=True,
    )
    parser.add_argument(
        "--lexicon-dir",
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        default="kg_social_v3",
    )

    args = parser.parse_args()

    entities = extract_entities(args.lexicon_dir)

    frequency = count_entity_frequency(
        # Test text must not influence graph entity selection or ranking.
        [args.train],
        entities.keys(),
    )

    triples, entity_info = build_graph(
        entities,
        frequency,
    )

    save_outputs(
        args.output_dir,
        triples,
        entity_info,
    )


if __name__ == "__main__":
    main()

