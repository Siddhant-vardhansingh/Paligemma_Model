from dataclasses import dataclass
import torch
import torch.nn as nn
import math

@dataclass
class SigLipConfig:
    hidden_size = 768
    intermediate_size = 3072
    num_hidden_layer = 12 
    num_attention_head = 12 ## n_head
    num_channel = 3 ## RGB
    image_size = 224
    patch_size = 16
    layer_norm_eps = 1e-6
    attention_dropout = 0.0
    num_image_tokens: int = None

class SigLipVisionEmbedding(nn.Module):
    def __init__(self, config: SigLipConfig):
        super().__init__()
        self.config = config
        self.patch_embedding = nn.Conv2d(in_channels=config.num_channel, out_channels=config.hidden_size, kernel_size=config.patch_size, stride=config.patch_size, padding=0)
        self.num_patches = (config.image_size // config.patch_size) ** 2
        self.num_position = self.num_patches
        self.positional_embedding = nn.Embedding(self.num_position, config.hidden_size)
        self.register_buffer("position_ids", torch.arange(self.num_position).expand(1, -1), persistent=False)

    def forward(self, x):
        _, _, height, width = x.shape ### Batch, Channel[R, G, B], height, width
        x_patch_embd = self.patch_embedding(x) ## Batch, Channel, height, width --> Batch, Embd_Dim, Num_patch (After Flatten and Transpose)
        x_patch_embd = x_patch_embd.flatten(2)
        x_patch_embd = x_patch_embd.transpose(1, 2)

        embd = x_patch_embd + self.positional_embedding(self.position_ids)
        return embd
    

class SigLipAttentionBlock(nn.Module):
    def __init__(self,config: SigLipConfig):
        super().__init__()
        self.config = config
        self.head_dim = config.hidden_size // config.num_attention_head
        assert config.hidden_size % config.num_attention_head == 0
        self.Q_Proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.K_Proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.V_Proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.O_Proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape ### Batch, Seq, Embd_dim
        query = self.Q_Proj(x)
        key = self.K_Proj(x)
        value = self.V_Proj(x)
        ### B, Seq_len, Embd_Dim ---> B, Seq_len, n_head, head_dim
        query = query.view(batch_size, seq_len, self.config.num_attention_head, self.head_dim).transpose(1,2)
        key = key.view(batch_size, seq_len, self.config.num_attention_head, self.head_dim).transpose(1,2)
        value = value.view(batch_size, seq_len, self.config.num_attention_head, self.head_dim).transpose(1,2)
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attention_scores.size() != (batch_size, self.config.num_attention_head, seq_len, seq_len):
            raise ValueError(
                f"Attention Score is not of correct shape. Current shape {attention_scores.size()}"
            )
        attn_weights = nn.functional.softmax(attention_scores, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.config.attention_dropout, training=self.training)
        attn_output = attn_weights @ value
        if attn_output.size() != (batch_size, self.config.num_attention_head, seq_len, self.head_dim):
            raise ValueError(
                f"Attention Output is not of correct shape. Current shape {attn_output.size()}"
            )
        attn_output = self.O_Proj(attn_output.transpose(1, 2).contiguous().reshape(batch_size, seq_len, self.config.hidden_size))
        return attn_output

class SigLipMLP(nn.Module):
    def __init__(self, config: SigLipConfig):
        super().__init__()
        self.config = config
        self.ffn1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.ffn2 = nn.Linear(config.intermediate_size, config.hidden_size)
    
    def forward(self, x):
        x = self.ffn2(nn.functional.gelu(self.ffn1(x), approximate="tanh"))
        return x

class SigLipVisionEncoder(nn.Module):
    def __init__(self, config: SigLipConfig):
        super().__init__()
        self.config = config
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attention_block = SigLipAttentionBlock(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.multi_layer_perceptron = SigLipMLP(config)

    def forward(self, x):
        x = x + self.self_attention_block(self.layer_norm1(x))
        x = x + self.multi_layer_perceptron(self.layer_norm2(x))
        return x
        

class SigLipVisionTransformer(nn.Module):
    def __init__(self, config: SigLipConfig):
        super().__init__()
        self.config = config
        self.embedding = SigLipVisionEmbedding(config)
        self.encoder = nn.ModuleList([SigLipVisionEncoder(config) for _ in range(config.num_hidden_layer)])
        self.final_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    
    def forward(self, x):
        x = self.embedding(x)
        for encoder_block in self.encoder:
            x = encoder_block(x)
        x = self.final_layer_norm(x)
        return x


class SigLipModel(nn.Module):
    def __init__(self, config: SigLipConfig):
        super().__init__()
        self.config = config
        self.visionModel = SigLipVisionTransformer(config)
    
    def forward(self, pixel_value):
        return self.visionModel(pixel_value)

