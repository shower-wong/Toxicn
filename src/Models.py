from transformers import BertModel
# from chinesebert import ChineseBertForMaskedLM, ChineseBertTokenizerFast, ChineseBertConfig
from src.BERT import BertModel
import torch
import torch.nn as nn
from torch.autograd import Variable
import numpy as np
import json
import os

# 2022.4.28 Glove + LSTM
class BiLSTM(nn.Module):
    def __init__(self, config, embedding_weight):
        super(BiLSTM, self).__init__()
        self.device = config.device
        self.vocab_size = embedding_weight.shape[0]
        self.embed_dim = embedding_weight.shape[1]
        # Embedding Layer
        embedding_weight = torch.from_numpy(embedding_weight).float()        
        embedding_weight = Variable(embedding_weight, requires_grad=config.if_grad)
        self.embedding = nn.Embedding(self.vocab_size, self.embed_dim, _weight=embedding_weight)
        # Encoder layer
        self.bi_lstm = nn.LSTM(self.embed_dim, config.lstm_hidden_dim, bidirectional=True, batch_first=True) 

    def forward(self, **kwargs):
        emb = self.embedding(kwargs["title_text_token_ids"].to(self.device)) # [batch, len] --> [batch, len, embed_dim]
        lstm_out, _ = self.bi_lstm(emb)  # [batch, len, embed_dim] --> [batch, len, lstm_hidden_dim*2]
        lstm_out_pool = torch.mean(lstm_out, dim=1)  # [batch, lstm_hidden_dim*2]
        return lstm_out, lstm_out_pool
    

class Bert_Layer(torch.nn.Module):
    def __init__(self, config):
        super(Bert_Layer, self).__init__()
        # self.use_cuda = kwargs['use_cuda']
        self.device = config.device
        # BERT/Roberta
        self.bert_layer = BertModel.from_pretrained(config.model_name)
        # ChineseBERT
        # self.config = ChineseBertConfig.from_pretrained(config.model_name)
        # self.bert_layer = ChineseBertForMaskedLM.from_pretrained("ShannonAI/ChineseBERT-base", config=self.config)
        self.dim = config.vocab_dim

    def forward(self, **kwargs):
        bert_output = self.bert_layer(input_ids=kwargs['text_idx'].to(self.device),
                                 token_type_ids=kwargs['text_ids'].to(self.device),
                                 attention_mask=kwargs['text_mask'].to(self.device),
                                 toxic_ids=kwargs["toxic_ids"].to(self.device))
        return bert_output[0], bert_output[1]


class TwoLayerFFNNLayer(nn.Module):
    """
    使用低初始权重的门控残差融合。
    初始状态接近原始 BERT，训练后再逐渐学习使用 KG。
    """

    def __init__(self, config):
        super(TwoLayerFFNNLayer, self).__init__()

        self.bert_dim = config.vocab_dim
        self.kg_dim = 128

        # ID 0 是 padding，实体 ID 为 1～3399。
        project_dir = os.path.dirname(os.path.dirname(__file__))
        kg_dir = os.path.join(project_dir, "kg_social_v3")
        with open(
            os.path.join(kg_dir, "entity2id_v3.json"),
            "r",
            encoding="utf-8",
        ) as f:
            entity2id = json.load(f)

        raw_triples = []
        relation_names = set()
        with open(
            os.path.join(kg_dir, "social_triples_v3.txt"),
            "r",
            encoding="utf-8",
        ) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 3:
                    continue
                head, relation, tail = parts
                if head in entity2id and tail in entity2id:
                    raw_triples.append((head, relation, tail))
                    relation_names.add(relation)

        relation2id = {
            relation: idx
            for idx, relation in enumerate(sorted(relation_names), start=1)
        }
        inverse_relation2id = {
            relation: idx + len(relation2id)
            for idx, relation in enumerate(sorted(relation_names), start=1)
        }
        num_entities = max(map(int, entity2id.values()), default=0) + 1
        self.num_kg_entities = num_entities

        self.kg_embedding = nn.Embedding(
            num_embeddings=num_entities,
            embedding_dim=self.kg_dim,
            padding_idx=0,
        )
        self.relation_embedding = nn.Embedding(
            len(relation2id) + len(inverse_relation2id) + 1,
            self.kg_dim,
            padding_idx=0,
        )

        neighbors = {idx: [] for idx in range(num_entities)}
        for head, relation, tail in raw_triples:
            head_id = int(entity2id[head])
            tail_id = int(entity2id[tail])
            relation_id = relation2id[relation]
            neighbors[head_id].append((tail_id, relation_id))
            neighbors[tail_id].append(
                (head_id, inverse_relation2id[relation])
            )

        max_neighbors = int(getattr(config, "kg_max_neighbors", 12))
        neighbor_ids = torch.zeros(
            (num_entities, max_neighbors), dtype=torch.long
        )
        neighbor_relation_ids = torch.zeros(
            (num_entities, max_neighbors), dtype=torch.long
        )
        for entity_id, values in neighbors.items():
            for index, (neighbor_id, relation_id) in enumerate(
                sorted(set(values))[:max_neighbors]
            ):
                neighbor_ids[entity_id, index] = neighbor_id
                neighbor_relation_ids[entity_id, index] = relation_id
        self.register_buffer("neighbor_ids", neighbor_ids)
        self.register_buffer(
            "neighbor_relation_ids", neighbor_relation_ids
        )
        self.kg_hops = int(getattr(config, "kg_hops", 2))
        self.kg_margin = float(getattr(config, "kg_margin", 1.0))


        fusion_dim = self.bert_dim

        self.kg_projection = nn.Sequential(
            nn.Linear(self.kg_dim, self.bert_dim),
            nn.Tanh(),
            nn.Dropout(config.dropout),
        )
        self.kg_attention = nn.Sequential(
            nn.Linear(self.kg_dim + self.bert_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

        # 根据 BERT 和 KG 动态决定知识占比。
        self.fusion_gate = nn.Linear(
            self.bert_dim * 2,
            self.bert_dim,
        )

        # 初始 gate 很小，先接近原始 BERT。
        nn.init.zeros_(self.fusion_gate.weight)
        nn.init.constant_(self.fusion_gate.bias, -2.0)

        self.fusion_norm = nn.LayerNorm(self.bert_dim)
        self.dropout = nn.Dropout(config.dropout)

        self.model = nn.Sequential(
            nn.Linear(self.bert_dim, config.fc_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.4),

            nn.Linear(config.fc_hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),

            nn.Linear(256, config.num_classes)
        )

    def _neighbor_messages(self, entity_ids):
        neighbor_ids = self.neighbor_ids[entity_ids]
        relation_ids = self.neighbor_relation_ids[entity_ids]
        mask = (neighbor_ids != 0).unsqueeze(-1).float()
        messages = (
            self.kg_embedding(neighbor_ids)
            + self.relation_embedding(relation_ids)
        )
        mean = (
            (messages * mask).sum(dim=-2)
            / mask.sum(dim=-2).clamp(min=1.0)
        )
        return mean, neighbor_ids, relation_ids, mask

    def kg_auxiliary_loss(self, kg_ids):
        """TransE-style loss on graph edges touched by the current batch."""
        kg_ids = kg_ids.to(
            self.kg_embedding.weight.device,
            dtype=torch.long,
        )
        tail_ids = self.neighbor_ids[kg_ids]
        relation_ids = self.neighbor_relation_ids[kg_ids]
        valid = tail_ids != 0
        if not valid.any():
            return self.kg_embedding.weight.sum() * 0.0

        head = self.kg_embedding(kg_ids).unsqueeze(-2)
        relation = self.relation_embedding(relation_ids)
        positive_tail = self.kg_embedding(tail_ids)
        negative_ids = torch.randint(
            1,
            self.num_kg_entities,
            tail_ids.shape,
            device=tail_ids.device,
        )
        negative_tail = self.kg_embedding(negative_ids)

        positive_score = torch.norm(
            head + relation - positive_tail, p=1, dim=-1
        )
        negative_score = torch.norm(
            head + relation - negative_tail, p=1, dim=-1
        )
        loss = torch.relu(
            self.kg_margin + positive_score - negative_score
        )
        return loss[valid].mean()

    def forward(
        self,
        att_input,
        pooled_emb,
        kg_ids=None,
    ):
        pooled_emb = self.dropout(pooled_emb)

        if kg_ids is None:
            return self.model(pooled_emb)

        kg_ids = kg_ids.to(
            pooled_emb.device,
            dtype=torch.long,
        )

        entity_emb = self.kg_embedding(kg_ids)
        hop1, neighbor_ids, relation_ids, neighbor_mask = (
            self._neighbor_messages(kg_ids)
        )
        graph_emb = entity_emb + hop1

        if self.kg_hops >= 2:
            hop2, _, _, _ = self._neighbor_messages(neighbor_ids)
            first_level = (
                self.kg_embedding(neighbor_ids)
                + self.relation_embedding(relation_ids)
                + hop2
            )
            hop2_to_source = (
                (first_level * neighbor_mask).sum(dim=2)
                / neighbor_mask.sum(dim=2).clamp(min=1.0)
            )
            graph_emb = graph_emb + 0.5 * hop2_to_source

        entity_mask = kg_ids != 0
        text_context = pooled_emb.unsqueeze(1).expand(
            -1, kg_ids.size(1), -1
        )
        attention_score = self.kg_attention(
            torch.cat([graph_emb, text_context], dim=-1)
        ).squeeze(-1)
        attention_score = attention_score.masked_fill(
            ~entity_mask, -1e4
        )
        attention_weight = torch.softmax(attention_score, dim=1)
        attention_weight = attention_weight * entity_mask.float()
        attention_weight = attention_weight / attention_weight.sum(
            dim=1, keepdim=True
        ).clamp(min=1e-6)
        kg_pooled = torch.sum(
            graph_emb * attention_weight.unsqueeze(-1), dim=1
        )
        kg_vec = self.kg_projection(kg_pooled)

        gate_input = torch.cat(
            [pooled_emb, kg_vec],
            dim=-1,
        )
        gate = torch.sigmoid(
            self.fusion_gate(gate_input)
        )

        fused = pooled_emb + gate * kg_vec

        # 未命中任何实体时，严格使用原始 BERT。
        has_kg = (kg_ids != 0).any(
            dim=1,
            keepdim=True,
        ).to(pooled_emb.dtype)

        fused = (
            has_kg * self.fusion_norm(fused)
            + (1.0 - has_kg) * pooled_emb
        )

        return self.model(fused)

