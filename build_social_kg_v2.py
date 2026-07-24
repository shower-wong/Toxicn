#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_social_kg_v2.py

用途：
1. 只使用训练集标签挖掘社会背景词典，避免测试集标签泄漏。
2. 测试集只用于计算词典覆盖率。
3. 合并作者原有 lexicon/*.json。
4. 输出：
   - social_lexicon_v2.json
   - social_triples_v2.txt
   - social_kg_report_v2.json

运行位置：
    ToxiCN_ex/

运行命令：
    python build_social_kg_v2.py \
        --train ToxiCN/data/train.json \
        --test ToxiCN/data/test.json \
        --lexicon-dir ToxiCN/lexicon \
        --output-dir kg_social_v2
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple


TOPIC_MAP = {
    "race": "race",
    "region": "region",
    "gender": "gender",
    "lgbt": "lgbt",
}

# 只作为关系类型，不直接把这些词当作毒性判据。
ATTACK_PATTERNS = {
    "dehumanization": [
        "畜生", "牲口", "动物", "猩猩", "猴", "蛆", "虫", "狗", "猪",
        "不是人", "不算人", "也配做人",
    ],
    "violence": [
        "杀", "打死", "掐死", "弄死", "砍", "冲爆", "清除", "消灭",
        "滚出去", "赶出去", "驱逐",
    ],
    "disgust": [
        "恶心", "臭", "脏", "丑", "反胃", "恶熏", "污染",
    ],
    "inferiority": [
        "低等", "劣等", "智商低", "不正常", "异类", "坏种", "废物",
        "不配", "天生坏",
    ],
    "sexual_shaming": [
        "婊", "鸡", "荡妇", "媚外", "倒贴", "非处", "玩过", "接盘",
        "easy girl", "ez",
    ],
    "stereotype": [
        "都这样", "天生", "一向", "全是", "普遍", "骨子里", "祖传",
    ],
}

# 常见变体仅作为种子；最终仍需训练集频次和分布支持。
ALIAS_SEEDS = {
    "race": {
        "黑人": ["黑鬼", "黑蛆", "泥哥", "泥搁", "倪格", "尼哥", "默", "小黑"],
        "外国人": ["外来户", "洋人"],
    },
    "region": {
        "河南人": ["豫人"],
        "东北人": ["东北银"],
        "上海人": ["上海银"],
        "新疆人": ["疆人"],
    },
    "gender": {
        "女性": ["女人", "女的", "母人", "小仙女", "小藓女"],
        "男性": ["男人", "男的", "国男", "普信男"],
        "女权": ["女拳", "拳师", "女权师"],
        "舔狗": ["龟男", "供养者"],
    },
    "lgbt": {
        "同性恋": ["txl", "通讯录", "基佬", "同", "男同", "女同"],
        "跨性别": ["跨子", "变性人"],
    },
}

NEGATION_OR_QUOTE_MARKERS = [
    "反对歧视", "不要歧视", "不能歧视", "批评歧视", "所谓", "引用",
    "有人说", "他们说", "被骂", "被黑", "歧视是真的", "偏见",
]


def load_json(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} 顶层必须是 JSON 数组")
    return data


def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\s+", "", text)
    return text


def char_ngrams(text: str, min_n: int = 2, max_n: int = 6) -> Iterable[str]:
    text = normalize_text(text)
    # 去掉大部分标点，但保留中文、字母、数字。
    text = re.sub(r"[^\u4e00-\u9fff0-9a-z]+", "", text)
    for n in range(min_n, max_n + 1):
        if len(text) < n:
            continue
        for i in range(len(text) - n + 1):
            yield text[i:i + n]


def contains_marker(text: str, markers: Sequence[str]) -> bool:
    return any(marker in text for marker in markers)


def mine_candidates(
    train_data: List[dict],
    min_freq: int,
    min_toxic_freq: int,
    min_log_odds: float,
) -> Dict[str, dict]:
    toxic_counts = Counter()
    clean_counts = Counter()
    topic_counts: Dict[str, Counter] = defaultdict(Counter)
    toxic_total = 0
    clean_total = 0

    for row in train_data:
        text = normalize_text(row.get("content", ""))
        label = int(row.get("toxic", 0))
        topic = TOPIC_MAP.get(str(row.get("topic", "")).lower(), "general")

        # 每条样本内去重，防止长文本重复字符片段刷频次。
        grams = set(char_ngrams(text))

        if label == 1:
            toxic_total += 1
            toxic_counts.update(grams)
            topic_counts[topic].update(grams)
        else:
            clean_total += 1
            clean_counts.update(grams)

    vocab = set(toxic_counts) | set(clean_counts)
    candidates = {}

    # 加一平滑。
    for token in vocab:
        t = toxic_counts[token]
        c = clean_counts[token]
        total = t + c

        if total < min_freq or t < min_toxic_freq:
            continue

        toxic_rate = (t + 1.0) / (toxic_total + 2.0)
        clean_rate = (c + 1.0) / (clean_total + 2.0)
        log_odds = math.log(toxic_rate / clean_rate)

        if log_odds < min_log_odds:
            continue

        topic_distribution = {
            topic: counter[token]
            for topic, counter in topic_counts.items()
            if counter[token] > 0
        }
        main_topic = (
            max(topic_distribution, key=topic_distribution.get)
            if topic_distribution
            else "general"
        )

        candidates[token] = {
            "source": "train_mining",
            "main_topic": main_topic,
            "toxic_count": t,
            "clean_count": c,
            "toxic_ratio": round(t / max(total, 1), 6),
            "log_odds": round(log_odds, 6),
            "topic_distribution": topic_distribution,
        }

    return candidates


def load_author_lexicons(lexicon_dir: Path) -> Dict[str, dict]:
    result: Dict[str, dict] = {}

    if not lexicon_dir.exists():
        return result

    for path in sorted(lexicon_dir.glob("*.json")):
        topic = path.stem.lower()
        try:
            with path.open("r", encoding="utf-8") as f:
                obj = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        words: Set[str] = set()

        if isinstance(obj, list):
            for item in obj:
                if isinstance(item, str):
                    words.add(normalize_text(item))
                elif isinstance(item, dict):
                    for key in item.keys():
                        words.add(normalize_text(key))

        elif isinstance(obj, dict):
            for key, value in obj.items():
                words.add(normalize_text(key))
                if isinstance(value, list):
                    words.update(
                        normalize_text(x)
                        for x in value
                        if isinstance(x, str)
                    )

        for word in words:
            if not word:
                continue
            result[word] = {
                "source": "author_lexicon",
                "main_topic": TOPIC_MAP.get(topic, topic),
            }

    return result


def build_alias_entries(train_data: List[dict]) -> Dict[str, dict]:
    train_text = "\n".join(
        normalize_text(row.get("content", ""))
        for row in train_data
    )

    result: Dict[str, dict] = {}

    for topic, canonical_map in ALIAS_SEEDS.items():
        for canonical, aliases in canonical_map.items():
            canonical_norm = normalize_text(canonical)

            if canonical_norm in train_text:
                result.setdefault(
                    canonical_norm,
                    {
                        "source": "alias_seed",
                        "main_topic": topic,
                        "canonical": canonical_norm,
                        "relation": "canonical_form",
                    },
                )

            for alias in aliases:
                alias_norm = normalize_text(alias)
                # 只有训练集中真实出现过才加入。
                if alias_norm and alias_norm in train_text:
                    result[alias_norm] = {
                        "source": "alias_seed",
                        "main_topic": topic,
                        "canonical": canonical_norm,
                        "relation": "alias_of",
                    }

    return result


def detect_attack_relations(token: str) -> List[str]:
    relations = []
    for relation, patterns in ATTACK_PATTERNS.items():
        if contains_marker(token, patterns):
            relations.append(relation)
    return relations


def merge_entries(*entry_maps: Dict[str, dict]) -> Dict[str, dict]:
    merged: Dict[str, dict] = {}

    for mapping in entry_maps:
        for token, info in mapping.items():
            if token not in merged:
                merged[token] = dict(info)
                merged[token]["sources"] = [info.get("source", "unknown")]
            else:
                source = info.get("source", "unknown")
                if source not in merged[token]["sources"]:
                    merged[token]["sources"].append(source)

                # 优先保留训练挖掘出的统计信息。
                for key, value in info.items():
                    if key not in merged[token] or key in {
                        "toxic_count", "clean_count", "toxic_ratio",
                        "log_odds", "topic_distribution",
                    }:
                        merged[token][key] = value

    for token, info in merged.items():
        info["attack_relations"] = detect_attack_relations(token)

    return merged


def coverage(data: List[dict], vocabulary: Set[str]) -> dict:
    total = len(data)
    hit_samples = 0
    total_hits = 0
    topic_total = Counter()
    topic_hit = Counter()

    sorted_vocab = sorted(vocabulary, key=len, reverse=True)

    for row in data:
        text = normalize_text(row.get("content", ""))
        topic = str(row.get("topic", "general"))
        topic_total[topic] += 1

        hits = [token for token in sorted_vocab if token in text]
        if hits:
            hit_samples += 1
            total_hits += len(hits)
            topic_hit[topic] += 1

    return {
        "samples": total,
        "hit_samples": hit_samples,
        "sample_coverage": round(hit_samples / max(total, 1), 6),
        "average_hits_per_sample": round(total_hits / max(total, 1), 6),
        "topic_coverage": {
            topic: round(topic_hit[topic] / max(count, 1), 6)
            for topic, count in topic_total.items()
        },
    }


def write_outputs(
    entries: Dict[str, dict],
    output_dir: Path,
    train_report: dict,
    test_report: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    lexicon_path = output_dir / "social_lexicon_v2.json"
    triples_path = output_dir / "social_triples_v2.txt"
    report_path = output_dir / "social_kg_report_v2.json"

    with lexicon_path.open("w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)

    triples: Set[Tuple[str, str, str]] = set()

    for token, info in entries.items():
        topic = info.get("main_topic", "general")
        triples.add((token, "belongs_to_topic", topic))

        canonical = info.get("canonical")
        relation = info.get("relation")
        if canonical and relation:
            triples.add((token, relation, canonical))

        for attack_relation in info.get("attack_relations", []):
            triples.add((token, "has_attack_pattern", attack_relation))

        if info.get("source") == "train_mining":
            ratio_bucket = (
                "high_risk"
                if info.get("toxic_ratio", 0.0) >= 0.85
                else "medium_risk"
            )
            triples.add((token, "risk_level", ratio_bucket))

    with triples_path.open("w", encoding="utf-8") as f:
        for head, relation, tail in sorted(triples):
            f.write(f"{head}\t{relation}\t{tail}\n")

    report = {
        "entity_count": len(entries),
        "triple_count": len(triples),
        "train_coverage": train_report,
        "test_coverage_without_using_test_labels": test_report,
        "notes": [
            "候选词仅由训练集标签产生。",
            "测试集只用于无标签覆盖率统计。",
            "实体出现本身不等于毒性；模型仍需结合上下文。",
        ],
    }

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print(f"词典文件: {lexicon_path}")
    print(f"三元组文件: {triples_path}")
    print(f"统计报告: {report_path}")
    print(f"实体数量: {len(entries)}")
    print(f"三元组数量: {len(triples)}")
    print(f"训练集覆盖率: {train_report['sample_coverage']:.2%}")
    print(f"测试集覆盖率: {test_report['sample_coverage']:.2%}")
    print("=" * 70)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("ToxiCN/data/train.json"),
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=Path("ToxiCN/data/test.json"),
    )
    parser.add_argument(
        "--lexicon-dir",
        type=Path,
        default=Path("ToxiCN/lexicon"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("kg_social_v2"),
    )
    parser.add_argument("--min-freq", type=int, default=8)
    parser.add_argument("--min-toxic-freq", type=int, default=6)
    parser.add_argument("--min-log-odds", type=float, default=0.65)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_data = load_json(args.train)
    test_data = load_json(args.test)

    mined = mine_candidates(
        train_data=train_data,
        min_freq=args.min_freq,
        min_toxic_freq=args.min_toxic_freq,
        min_log_odds=args.min_log_odds,
    )
    author_entries = load_author_lexicons(args.lexicon_dir)
    alias_entries = build_alias_entries(train_data)

    entries = merge_entries(
        author_entries,
        alias_entries,
        mined,
    )

    vocabulary = set(entries)
    train_report = coverage(train_data, vocabulary)
    test_report = coverage(test_data, vocabulary)

    write_outputs(
        entries=entries,
        output_dir=args.output_dir,
        train_report=train_report,
        test_report=test_report,
    )


if __name__ == "__main__":
    main()
