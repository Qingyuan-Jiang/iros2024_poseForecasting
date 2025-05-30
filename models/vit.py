import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, raw_dim, model_dim, num_heads, n_feat, dropout=0.1):
        super(SelfAttention, self).__init__()
        self.raw_dim = raw_dim
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.n_feat = n_feat
        self.dropout = dropout
        # self.head_dim = model_dim // num_heads

        # assert (self.head_dim * num_heads == model_dim), "Embedding size needs to be divisible by heads"

        self.emb = nn.Linear(self.raw_dim, self.model_dim, bias=False)
        self.values = nn.Linear(self.model_dim, self.model_dim, bias=False)
        self.keys = nn.Linear(self.model_dim, self.model_dim, bias=False)
        self.queries = nn.Linear(self.model_dim, self.model_dim, bias=False)
        self.fc_out = nn.Linear(num_heads * self.model_dim, model_dim)

        self.self_attn = nn.MultiheadAttention(model_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(model_dim, eps=1e-5)
        self.norm2 = nn.LayerNorm(model_dim, eps=1e-5)
        self.relu = nn.ReLU()
        self.dropout_layer = nn.Dropout(self.dropout)
        self.linear1 = nn.Linear(model_dim, self.n_feat)
        self.linear2 = nn.Linear(self.n_feat, self.model_dim)

    def forward(self, source_seq, pos_encodings=None):
        # N = query.shape[0]
        # value_len, key_len, query_len = values.shape[1], keys.shape[1], query.shape[1]
        #
        # # Split the embedding into self.heads different pieces
        # values = values.reshape(N, value_len, self.heads, self.head_dim)
        # keys = keys.reshape(N, key_len, self.heads, self.head_dim)
        # queries = query.reshape(N, query_len, self.heads, self.head_dim)
        source_seq = source_seq + pos_encodings if pos_encodings is not None else source_seq
        emb = self.emb(source_seq)
        values = self.values(emb)
        keys = self.keys(emb)
        queries = self.queries(emb)
        attn_output, attn_weights = self.self_attn(queries, keys, values, need_weights=False)

        #
        # # Scaled dot-product attention
        # attention = (queries @ keys.transpose(3, 2)) / self.head_dim ** 0.5
        # if mask is not None:
        #     attention = attention.masked_fill(mask == 0, float("-1e20"))
        #
        # attention = torch.nn.functional.softmax(attention, dim=3)
        # out = attention @ values

        # out = out.reshape(N, query_len, self.heads * self.head_dim)
        norm_attn = self.dropout_layer(attn_output) + emb
        norm_attn = self.norm1(norm_attn)

        output = self.linear1(norm_attn)
        output = self.relu(output)
        output = self.dropout_layer(output)
        output = self.linear2(output)
        output = self.dropout_layer(output) + norm_attn
        output = self.norm2(output)

        return output


# class TransformerBlock(nn.Module):
#     def __init__(self, embed_size, heads, dropout, forward_expansion):
#         super(TransformerBlock, self).__init__()
#         self.attention = SelfAttention(embed_size, heads)
#         self.norm1 = nn.LayerNorm(embed_size)
#         self.norm2 = nn.LayerNorm(embed_size)
#
#         self.feed_forward = nn.Sequential(
#             nn.Linear(embed_size, forward_expansion * embed_size),
#             nn.ReLU(),
#             nn.Linear(forward_expansion * embed_size, embed_size),
#         )
#
#         self.dropout = nn.Dropout(dropout)
#
#     def forward(self, value, key, query, mask):
#         attention = self.attention(value, key, query, mask)
#
#         # Add skip connection, run through normalization and finally dropout
#         x = self.dropout(self.norm1(attention + query))
#         forward = self.feed_forward(x)
#         out = self.dropout(self.norm2(forward + x))
#         return out


class PoseTransformer(nn.Module):
    def __init__(self, cfg):
        super(PoseTransformer, self).__init__()

        n_joints = cfg['dataset_specs']['n_joints']
        n_poses = cfg['dataset_specs']['n_hist']
        num_layers = cfg['model_specs']['num_layers']
        heads = cfg['model_specs']['heads']
        embed_size = cfg['model_specs']['embed_size']
        n_feats = cfg['model_specs']['n_feats']
        dropout = cfg['model_specs']['dropout']
        n_dim = n_joints * 3
        self.n_joints = n_joints

        self.embed_size = embed_size

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Positional Encoding
        self.pe = nn.Parameter(torch.randn(n_poses, n_joints * 3))

        self.layers = nn.ModuleList(
            [
                SelfAttention(
                    n_dim,
                    embed_size,
                    heads,
                    n_feats,
                    dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.fc_out = nn.Linear(embed_size, n_dim)

    def forward(self, poses_inp):
        x = poses_inp['pose']['pose'].to(self.device)
        bs = x.shape[0]
        ss = x.shape[1]
        x = x.reshape(bs, ss, -1)
        # N, sequence_length = x.shape[0], x.shape[1]

        # x = x + self.pe[:sequence_length].unsqueeze(0)

        pose_pred = x
        for layer in self.layers:
            x = layer(x)
            out = self.fc_out(x)
            pose_pred = torch.cat((pose_pred, out), dim=1)
            x = pose_pred[:, -ss:, :]

        # out = self.fc_out(x)
        # out = out.reshape(bs, -1, 21, 3)
        pose_pred = pose_pred[:, -ss:, :]
        pose_pred = pose_pred.reshape(bs, -1, self.n_joints, 3)
        pred_info = {'pose': pose_pred}
        pred = {'pose': pred_info}

        return pred

    def load_model(self, pathnet_path, posenet_path,
                   device=torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        # self.pathnet.load_state_dict(torch.load(pathnet_path, map_location=device))
        self.load_state_dict(torch.load(posenet_path, map_location=device))

    def save_model(self, pathnet_path, posenet_path):
        # torch.save(self.layers.state_dict(), pathnet_path)
        torch.save(self.state_dict(), posenet_path)

# # Sample usage
# model = PoseTransformer(n_poses=15)
# x = torch.rand(10, 15, 63)  # 10 sequences, 15 poses, 63 (21x3) dimensions
# out = model(x)
# print(out.shape)  # torch.Size([10, 15, 63])
