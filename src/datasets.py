import re
import json, time, random, torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, AutoTokenizer
# from chinesebert import ChineseBertForMaskedLM, ChineseBertTokenizerFast, ChineseBertConfig
from tqdm import tqdm
import os
import jieba
# from nltk.corpus import stopwords
# from src.helper import *
from importlib import import_module
import pickle as pkl
import time
from datetime import timedelta


MAX_VOCAB_SIZE = 10000
UNK, PAD = '<UNK>', '<PAD>'

def token_to_index(token, config): 
    vocab = pkl.load(open(config.vocab_path, 'rb'))
    # print(f"Vocab size: {len(vocab)}")

    words_line = []
    if len(token) < config.pad_size:
        token.extend([PAD] * (config.pad_size - len(token)))
    else:
        token = token[:config.pad_size]

    # word to id
    for word in token:
        words_line.append(vocab.get(word, vocab.get(UNK)))
    return words_line

# 获取dirty_word的索引
def get_dirty_words(path):
    with open(path, 'r') as f:
        data = json.load(f)    
    dirty_words = list(data.values())
    return dirty_words

def get_all_dirty_words(base_path):
    all_dirty_words = []
    paths = ["general.json", "LGBT.json", "region.json", "sexism.json", "racism.json"]
    for i in paths:
        all_dirty_words.append(get_dirty_words(base_path + i))
    return all_dirty_words

def get_toxic_id(text_idx, toxic_ids, dirty_words, toxic_index):
    for dirty_word in dirty_words:
        for index, token in enumerate(text_idx):
            if token == 0:
                break
            if token != dirty_word[0]:  # 第一个字符不是dirty_word的词首
                continue
            else:
                flag = 1
                start_index = index
                end_index = index+1
                for i in range(len(dirty_word[1:])):
                    if end_index >= len(text_idx):  # 越界
                        flag = 0
                        break
                    if text_idx[end_index] != dirty_word[1+i]:  # 后续单词非dirty词
                        flag = 0
                        break
                    end_index += 1
            if flag:
                for dirty_index in range(start_index, end_index):  # 对含脏词的span打上类别label
                    toxic_ids[dirty_index] = toxic_index
    # print(toxic_ids)
    return toxic_ids
       
def get_all_toxic_id(pad_size, text_idx, all_dirty_words):
    toxic_ids = [0 for i in range(pad_size)]
    for toxic_index, dirty_words in enumerate(all_dirty_words):
        toxic_ids = get_toxic_id(text_idx, toxic_ids, dirty_words, toxic_index+1)
    return toxic_ids

class Datasets(Dataset):
    '''
    The dataset based on Bert.
    '''
    def __init__(self, kwargs, data_name, add_special_tokens=True, not_test=True):
        self.kwargs = kwargs
        self.not_test = not_test
        self.data_name = data_name
        self.lexicon_base_path = kwargs.lexicon_path
        self.max_tok_len = kwargs.pad_size
        self.add_special_tokens = add_special_tokens  
        # self.tokenizer = BertTokenizer.from_pretrained('resources/scibert_scivocab_cased')
        # self.tokenizer = BertTokenizer.from_pretrained(kwargs.model_name)
        # BERT/Roberta
        self.tokenizer = AutoTokenizer.from_pretrained(kwargs.model_name)
        # ChineseBERT
        # self.tokenizer = ChineseBertTokenizerFast.from_pretrained(kwargs.model_name)
        # self.word2vec_path = kwargs.word2vec_path
        with open(data_name, 'r') as f:
            self.data_file = json.load(f)


        # =========================
        # Load Social Knowledge Graph V3
        # =========================
        project_dir = os.path.dirname(os.path.dirname(__file__))
        kg_dir = os.path.join(project_dir, "kg_social_v3")

        entity_path = os.path.join(
            kg_dir,
            "entity2id_v3.json",
        )

        lexicon_path = os.path.join(
            kg_dir,
            "social_lexicon_v3.json",
        )

        triple_path = os.path.join(
            kg_dir,
            "social_triples_v3.txt",
        )

        with open(entity_path, "r", encoding="utf-8") as f:
            all_entity2id = json.load(f)

        with open(lexicon_path, "r", encoding="utf-8") as f:
            social_lexicon = json.load(f)

        # 只使用能够在原始文本中出现的词典实体。
        # “属性:地域歧视”等图谱节点不参与字符串匹配。
        self.entity2id = {}
        self.entity_frequency = {}

        for entity, info in social_lexicon.items():
            if entity not in all_entity2id:
                continue
            frequency = int(info.get("frequency", 0))
            if entity.isdigit() or frequency < 2:
                continue
            # Keep common one-character slurs while suppressing rare,
            # ambiguous one-character substring matches.
            if len(entity) == 1 and frequency < 5:
                continue

            self.entity2id[entity] = int(all_entity2id[entity])
            self.entity_frequency[entity] = frequency

        # 先按长度降序，再按语料频率降序。
        self.match_entities = sorted(
            self.entity2id.keys(),
            key=lambda entity: (
                -len(entity),
                -self.entity_frequency.get(entity, 0),
                entity,
            ),
        )

        triple_count = 0
        with open(triple_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    triple_count += 1

        print("KG V3 Match Entity:", len(self.entity2id))
        print("KG V3 Triple:", triple_count)

        self.preprocess_data()

    def match_kg_entities(self, text, max_entities=8):
        """
        最长实体优先、位置不重叠，最多保留 max_entities 个实体。
        返回固定长度的实体 ID 列表。
        """
        candidates = []

        for entity in self.match_entities:
            start = text.find(entity)

            while start != -1:
                end = start + len(entity)

                candidates.append(
                    {
                        "entity": entity,
                        "start": start,
                        "end": end,
                        "length": len(entity),
                        "frequency": self.entity_frequency.get(
                            entity,
                            0,
                        ),
                        "id": self.entity2id[entity],
                    }
                )

                start = text.find(entity, start + 1)

        # 长词优先；长度相同时，高频词优先。
        candidates.sort(
            key=lambda item: (
                -item["length"],
                -item["frequency"],
                item["start"],
            )
        )

        selected = []
        occupied_spans = []

        for item in candidates:
            overlaps = any(
                not (
                        item["end"] <= span_start
                        or item["start"] >= span_end
                )
                for span_start, span_end in occupied_spans
            )

            if overlaps:
                continue

            selected.append(item)
            occupied_spans.append(
                (item["start"], item["end"])
            )

            if len(selected) >= max_entities:
                break

        # 恢复文本中的出现顺序。
        selected.sort(key=lambda item: item["start"])

        kg_ids = [
            item["id"]
            for item in selected
        ]

        while len(kg_ids) < max_entities:
            kg_ids.append(0)

        return kg_ids



    def preprocess_data(self):
        print('Preprocessing Data {} ...'.format(self.data_name))
        # word2idx, embedding_matrix = load_word2vec_matrix(self.word2vec_path)
        data_time_start=time.time()
        all_dirty_words = get_all_dirty_words(self.lexicon_base_path)

        for row in tqdm(self.data_file):
            ori_text = row['content']
            row["kg_ids"] = self.match_kg_entities(
                ori_text,
                max_entities=8,
            )

            text = self.tokenizer(ori_text, add_special_tokens=self.add_special_tokens,
                                  max_length=int(self.max_tok_len), padding='max_length', truncation=True)
            # For BERT
            row['text_idx'] = text['input_ids']
            row['text_ids'] = text['token_type_ids']
            row['text_mask'] = text['attention_mask']                
            row['toxic_ids'] = get_all_toxic_id(self.max_tok_len, row['text_idx'], all_dirty_words)

            # for glove
            # sub_text = re.sub(u"([^\u0030-\u0039\u0041-\u005a\u0061-\u007a])"," ",ori_text)
            # text_token = [w for w in ori_text]
            # row["text_token_ids"] = token_to_index(text_token, self.kwargs)
            # row["text_token_len"] = len(row["text_token_ids"])
            # row["text_token_ids"] = pad_token_seq(row["text_token_ids"], self.max_tok_len)

        data_time_end = time.time()
        print("... finished preprocessing cost {} ".format(data_time_end-data_time_start))

    # def get_key(self, index):
    #     path = "data/label/level_" + str(index) + '.json'
    #     with open(path, 'r+') as file:
    #         content=file.read()   
    #     key = json.loads(content)
    #     return key
    
    # def convert_one_hot(self, data, one_hot, length):
    #     data_ = [0 for i in range(length)]
    #     for i in data:
    #         data_[one_hot[i]] = 1
    #     return data_

    def __len__(self):
        return len(self.data_file)

    def __getitem__(self, idx, corpus=None):
        row = self.data_file[idx]
        sample = {

                    # For BERT
                    'text_idx': row['text_idx'], 'text_ids': row['text_ids'], 'text_mask': row['text_mask'], 'toxic_ids': row['toxic_ids'],'kg_ids': row['kg_ids'],

                    # For GloVe
                    # 'text_token_ids': row["text_token_ids"]
                    'toxic': row["toxic_one_hot"], 'toxic_type': row["toxic_type_one_hot"], 'expression': row["expression_one_hot"], 'target': row["target"]
                }
        # For label
        # sample['label'] = row['label']
        return sample


class Dataloader(DataLoader):
    '''
    A batch sampler of a dataset. 
    '''
    def __init__(self, data, batch_size, shuffle=True, SEED=0):
        self.data = data
        self.batch_size = batch_size
        self.shuffle = shuffle 
        self.SEED = SEED
        random.seed(self.SEED)

        self.indices = list(range(len(data))) 
        if shuffle:
            random.shuffle(self.indices) 
        self.batch_num = 0 

    def __len__(self):
        return int(len(self.data) / float(self.batch_size))

    def num_batches(self):
        return len(self.data) / float(self.batch_size)

    def __iter__(self):
        self.indices = list(range(len(self.data)))
        if self.shuffle:
            random.shuffle(self.indices)
        return self

    def __next__(self):
        if self.indices != []:
            idxs = self.indices[:self.batch_size]
            batch = [self.data.__getitem__(i) for i in idxs]
            self.indices = self.indices[self.batch_size:]
            return batch
        else:
            raise StopIteration

    def get(self):
        self.reset() 
        return self.__next__()

    def reset(self):
        self.indices = list(range(len(self.data)))
        if self.shuffle: random.shuffle(self.indices)

def to_tensor(batch):
    '''
    Convert a batch data into tensor
    '''
    args = {}
    # For label
    # args["label"] = torch.tensor([b['label'] for b in batch])

    # For BERT  
    args['text_idx'] = torch.tensor([b['text_idx'] for b in batch])
    args['text_ids'] = torch.tensor([b['text_ids'] for b in batch])
    args['text_mask'] = torch.tensor([b['text_mask'] for b in batch])
    args['toxic_ids'] = torch.tensor([b['toxic_ids'] for b in batch])
    args['kg_ids'] = torch.tensor([b['kg_ids'] for b in batch], dtype=torch.long,)


    # For GloVe
    # args['text_token_len'] = torch.tensor([b['text_token_len'] for b in batch])
    # args['text_token_ids'] = torch.tensor([b['text_token_ids'] for b in batch])
    args['toxic'] = torch.tensor([b['toxic'] for b in batch])
    args['toxic_type'] = torch.tensor([b['toxic_type'] for b in batch])
    args['expression'] = torch.tensor([b['expression'] for b in batch])
    args['target'] = torch.tensor([b['target'] for b in batch])

    return args

def get_time_dif(start_time):
    """获取已使用时间"""
    end_time = time.time()
    time_dif = end_time - start_time
    return timedelta(seconds=int(round(time_dif)))

def convert_onehot(config, label):
    onehot_label = [0 for i in range(config.num_classes)]
    onehot_label[int(label)] = 1
    return onehot_label



