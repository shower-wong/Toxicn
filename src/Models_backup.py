from src.BERT import BertModel
import torch
import torch.nn as nn
from torch.autograd import Variable


class BiLSTM(nn.Module):
    def __init__(self, config, embedding_weight):
        super(BiLSTM, self).__init__()
        self.device = config.device
        self.vocab_size = embedding_weight.shape[0]
        self.embed_dim = embedding_weight.shape[1]

        embedding_weight = torch.from_numpy(embedding_weight).float()
        embedding_weight = Variable(
            embedding_weight,
            requires_grad=config.if_grad
        )

        self.embedding = nn.Embedding(
            self.vocab_size,
            self.embed_dim,
            _weight=embedding_weight
        )

        self.bi_lstm = nn.LSTM(
            self.embed_dim,
            config.lstm_hidden_dim,
            bidirectional=True,
            batch_first=True
        )

    def forward(self, **kwargs):
        emb = self.embedding(
            kwargs["title_text_token_ids"].to(self.device)
        )
        lstm_out, _ = self.bi_lstm(emb)
        lstm_out_pool = torch.mean(lstm_out, dim=1)
        return lstm_out, lstm_out_pool


class Bert_Layer(torch.nn.Module):
    def __init__(self, config):
        super(Bert_Layer, self).__init__()
        self.device = config.device
        self.bert_layer = BertModel.from_pretrained(
            config.model_name
        )
        self.dim = config.vocab_dim

    def forward(self, **kwargs):
        bert_output = self.bert_layer(
            input_ids=kwargs["text_idx"].to(self.device),
            token_type_ids=kwargs["text_ids"].to(self.device),
            attention_mask=kwargs["text_mask"].to(self.device),
            toxic_ids=kwargs["toxic_ids"].to(self.device),
        )
        return bert_output[0], bert_output[1]


class TwoLayerFFNNLayer(nn.Module):
    """
    BERT + KG fusion.
    No fusion_norm to avoid attribute mismatch.
    """

    def __init__(self, config):
        super(TwoLayerFFNNLayer, self).__init__()

        self.bert_dim = config.vocab_dim
        self.kg_dim = 128

        self.kg_embedding = nn.Embedding(
            num_embeddings=3400,
            embedding_dim=self.kg_dim,
            padding_idx=0,
        )

        self.kg_projection = nn.Sequential(
            nn.Linear(self.kg_dim, self.bert_dim),
            nn.Tanh(),
            nn.Dropout(config.dropout),
        )

        self.fusion_gate = nn.Linear(
            self.bert_dim * 2,
            self.bert_dim,
        )

        nn.init.zeros_(self.fusion_gate.weight)
        nn.init.constant_(self.fusion_gate.bias, -2.0)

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
            dtype=torch.long
        )

        kg_emb = self.kg_embedding(kg_ids)

        mask = (
            (kg_ids != 0)
            .unsqueeze(-1)
            .float()
        )

        kg_sum = (kg_emb * mask).sum(dim=1)
        kg_count = mask.sum(dim=1).clamp(min=1.0)

        kg_mean = kg_sum / kg_count
        kg_vec = self.kg_projection(kg_mean)

        gate_input = torch.cat(
            [pooled_emb, kg_vec],
            dim=-1
        )

        gate = torch.sigmoid(
            self.fusion_gate(gate_input)
        )

        fused = pooled_emb + gate * kg_vec

        return self.model(fused)
