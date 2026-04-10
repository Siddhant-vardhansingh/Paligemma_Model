import torch
from dataclasses import dataclass, field
from Modelling_SigLip import SigLipConfig, SigLipModel
from typing import Optional, Tuple, List
import math

@dataclass
class GemmaConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim=256
    max_position_embeddings=8192
    rms_norm_eps=1e-6
    rope_theta=10000.0
    attention_bias=False
    attention_dropout=0.0
    pad_token_id=None


@dataclass
class PaliGemmaConfig:
    vision_config:SigLipConfig = field(default_factory=SigLipConfig)
    text_config:GemmaConfig = field(default_factory=lambda: GemmaConfig(
        vocab_size=257216, 
        hidden_size=2048, 
        intermediate_size=16384, 
        num_hidden_layers=18, 
        num_attention_heads=8, 
        num_key_value_heads=1
    ))
    ignore_index=-100
    image_token_index=256000
    vocab_size=257152
    projection_dim=2048
    hidden_size=2048
    pad_token_id=None

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2] # Takes the first half of the last dimension
    x2 = x[..., x.shape[-1] // 2 :] # Takes the second half of the last dimension
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(Query, Key, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim) # Add the head dimension
    sin = sin.unsqueeze(unsqueeze_dim) # Add the head dimension
    # Apply the formula (34) of the Rotary Positional Encoding paper.
    q_embed = (Query * cos) + (rotate_half(Query) * sin)
    k_embed = (Key * cos) + (rotate_half(Key) * sin)
    return q_embed, k_embed

def kv_repeat(KV: torch.tensor, n_rep: int):
    batch, num_key_value_head, slen, head_dim = KV.shape
    if n_rep == 1:
        return KV
    KV = KV[:, :, None, :, :].expand(batch, num_key_value_head,n_rep, slen, head_dim)
    return KV.reshape(batch, num_key_value_head * n_rep, slen, head_dim)

class KVCache:
    def __init__(self):
        self.key_cache: List[torch.tensor] = []
        self.value_cache: List[torch.tensor] = []
    
    def num_items(self):
        if len(self.key_cache) == 0:
            return 0
        else:
            return self.key_cache[0].shape[-2]
        
    def update(self, key, value, layer_idx):
        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key)
            self.value_cache.append(value)
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value], dim=-2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

class GemmaRotaryEmbeddings(torch.nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()

        self.dim = dim # it is set to the head_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # Calculate the theta according to the formula theta_i = base^(-2i/dim) where i = 0, 1, 2, ..., dim // 2
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float() / self.dim))
        self.register_buffer("inv_freq", tensor=inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]
        self.inv_freq.to(x.device)
        # Copy the inv_freq tensor for batch in the sequence
        # inv_freq_expanded: [Batch_Size, Head_Dim // 2, 1]
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        # position_ids_expanded: [Batch_Size, 1, Seq_Len]
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            # Multiply each theta by the position (which is the argument of the sin and cos functions)
            # freqs: [Batch_Size, Head_Dim // 2, 1] @ [Batch_Size, 1, Seq_Len] --> [Batch_Size, Seq_Len, Head_Dim // 2]
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            # emb: [Batch_Size, Seq_Len, Head_Dim]
            emb = torch.cat((freqs, freqs), dim=-1)
            # cos, sin: [Batch_Size, Seq_Len, Head_Dim]
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

class GemmaAttention(torch.nn.Module):
    def __init__(self, config: GemmaConfig, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.is_causal = True
        assert config.hidden_size % config.num_attention_heads == 0
        self.q_proj = torch.nn.Linear(config.hidden_size, config.num_attention_heads * config.head_dim, bias=config.attention_bias)
        self.k_proj = torch.nn.Linear(config.hidden_size, config.num_key_value_heads * config.head_dim, bias=config.attention_bias)
        self.v_proj = torch.nn.Linear(config.hidden_size, config.num_key_value_heads * config.head_dim, bias=config.attention_bias)
        self.o_proj = torch.nn.Linear(config.num_attention_heads * config.head_dim, config.hidden_size, bias=config.attention_bias)
        self.rotary_embd = GemmaRotaryEmbeddings(
            config.head_dim,
            config.max_position_embeddings,
            base=config.rope_theta
        )

    def forward(self, attention_mask: Optional[torch.tensor] = None, position_ids: Optional[torch.tensor] = None, inputs_embd: Optional[torch.tensor] = None, kVCache:Optional[KVCache] = None):
        batch_size, seq_len, _ = inputs_embd.size()
        Query = self.q_proj(inputs_embd).view(batch_size, seq_len, self.config.num_attention_heads, self.config.head_dim).transpose(1, 2)
        Key = self.k_proj(inputs_embd).view(batch_size, seq_len, self.config.num_key_value_heads, self.config.head_dim).transpose(1, 2)
        Value = self.v_proj(inputs_embd).view(batch_size, seq_len, self.config.num_key_value_heads, self.config.head_dim).transpose(1, 2)

        cos, sin = self.rotary_embd(Value, position_ids, seq_len=None)
        Query, Key = apply_rotary_pos_emb(Query, Key, cos, sin)

        if kVCache is not None:
            Key, Value = kVCache.update(Key, Value, self.layer_idx)

        Key = kv_repeat(Key, self.num_key_value_groups)
        Value = kv_repeat(Value, self.num_key_value_groups)

        attn_score = Query @ Key.transpose(2, 3) / math.sqrt(self.config.head_dim)
        assert attention_mask is not None
        attn_score = attn_score + attention_mask
        
        attn_score = torch.nn.functional.softmax(attn_score, dim=-1, dtype=torch.float32).to(Query.dtype)
        
        attn_score = torch.nn.functional.dropout(attn_score, p=self.config.attention_dropout, training=self.training)
        
        attn = attn_score @ Value
        
        return self.o_proj(attn.transpose(1, 2).contiguous().view(batch_size, seq_len, -1))

class GemmaMLP(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = torch.nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = torch.nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = torch.nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
    
    def forward(self, x):
        return self.down_proj(torch.nn.functional.gelu(self.gate_proj(x), approximate='tanh') * self.up_proj(x))
    

class GemmaDecoderLayer(torch.nn.Module):
    def __init__(self, config: GemmaConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = GemmaAttention(config, layer_idx=layer_idx)
        self.rms_morn = torch.nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attn_encoding_norm = torch.nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = GemmaMLP(config)

    def forward(self, attention_mask: Optional[torch.tensor] = None, position_ids: Optional[torch.tensor] = None, inputs_embd: Optional[torch.tensor] = None, kVCache:Optional[KVCache] = None):
        x = inputs_embd + self.self_attn(attention_mask, position_ids, self.rms_morn(inputs_embd), kVCache)
        x = x + self.mlp(self.post_attn_encoding_norm(x))
        return x

class GemmaModel(torch.nn.Module):
    def __init__(self, config: GemmaConfig):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embd_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = torch.nn.ModuleList([
            GemmaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)
        ])

        self.norm = torch.nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, attention_mask: Optional[torch.tensor] = None, position_ids: Optional[torch.tensor] = None, inputs_embd: Optional[torch.tensor] = None, kVCache:Optional[KVCache] = None):
        normalizer = torch.tensor(self.config.hidden_size ** 0.5, dtype=inputs_embd.dtype)
        x = inputs_embd * normalizer
        for decoder_layer in self.layers:
            x = decoder_layer(
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embd=x,
                kVCache=kVCache
            )
        x = self.norm(x)
        return x

class PaliGemmaMultiModalProjector(torch.nn.Module):
    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        self.linear = torch.nn.Linear(config.vision_config.hidden_size, config.projection_dim, bias=True)

    def forward(self, image_features):
        x = self.linear(image_features)
        return x

class GemmaForCausalLM(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = GemmaModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.model.embd_tokens
    
    def tie_weights(self):
        self.lm_head.weight = self.model.embd_tokens.weight

    def forward(self, attention_mask: Optional[torch.tensor] = None, position_ids: Optional[torch.tensor] = None, inputs_embd: Optional[torch.tensor] = None, kVCache:Optional[KVCache] = None, labels = None):
        x = self.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embd=inputs_embd,
            kVCache=kVCache
        )

        x = self.lm_head(x)
        x = x.float()
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                x.view(-1, self.vocab_size),
                labels.view(-1)
            )

        return_data = {
            "logits": x,
            "loss": loss
        }

        if kVCache is not None:
            return_data['kV_Cache'] = kVCache

        return return_data

class PaliGemmaForConditionalGeneration(torch.nn.Module):
    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        self.config = config
        self.vision_tower = SigLipModel(config=config.vision_config)
        self.multi_modal_projector = PaliGemmaMultiModalProjector(config)
        self.language_modal = GemmaForCausalLM(config.text_config)
        self.pad_token_id = config.pad_token_id if config.pad_token_id is not None else -1
    
    def tie_weights(self):
        return self.language_modal.tie_weights()

    def _merge_input_ids_with_image_features(
        self, 
        image_feature: torch.Tensor, 
        input_embds: torch.Tensor,
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor, 
        kV_Cache: Optional[KVCache] = None
    ):
        _, _, embd_dim = image_feature.shape
        batch_size, sequence_length = input_ids.shape
        dtype = input_embds.dtype
        scaled_image_features = image_feature / (self.config.hidden_size ** 0.5)

        final_embedding = torch.zeros(batch_size, sequence_length, embd_dim, dtype=dtype)
        text_mask = (input_ids != self.config.image_token_index) & (input_ids != self.config.pad_token_id)
        image_mask = (input_ids == self.config.image_token_index)
        pad_mask = input_ids == self.config.pad_token_id

        text_mask_expanded = text_mask.unsqueeze(-1).expand(-1, -1, embd_dim)
        image_mask_expanded = image_mask.unsqueeze(-1).expand(-1, -1, embd_dim)
        pad_mask_expanded = pad_mask.unsqueeze(-1).expand(-1, -1, embd_dim)

        final_embedding = torch.where(text_mask_expanded, input_embds, final_embedding)
        final_embedding = final_embedding.masked_scatter(image_mask_expanded, scaled_image_features)
        final_embedding = torch.where(pad_mask_expanded,  torch.zeros_like(final_embedding), final_embedding)

        min_dtype = torch.finfo(dtype).min
        q_len = input_embds.shape[1]
        device = input_embds.device

        if kV_Cache is None or kV_Cache.num_items() == 0:
            # Standard causal mask
            causal_mask = torch.triu(
                torch.full((q_len, q_len), float("-inf"), device=device),
                diagonal=1
            )
            causal_mask = causal_mask.unsqueeze(0).expand(batch_size, -1, -1)

        else:
            assert q_len == 1
            kv_len = kV_Cache.num_items() + q_len

            causal_mask = torch.triu(
                torch.full((q_len, kv_len), float("-inf"), device=device),
                diagonal=1 + kV_Cache.num_items()
            )
            causal_mask = causal_mask.unsqueeze(0).expand(batch_size, -1, -1)

        # Add head dimension
        causal_mask = causal_mask.unsqueeze(1)


        if kV_Cache is not None and kV_Cache.num_items() > 0:
            position_ids = attention_mask.cumsum(-1)[:, -1]
            if position_ids.dim() == 1:
                position_ids = position_ids.unsqueeze(0)
        else:
            position_ids = (attention_mask.cumsum(-1)).masked_fill_((attention_mask == 0), 1)

        return final_embedding, causal_mask, position_ids



    def forward(self, input_ids: torch.LongTensor = None, pixel_values: torch.FloatTensor = None, attention_mask: Optional[torch.tensor] = None, kV_Cache: Optional[KVCache] = None) -> Tuple:
        assert torch.all(attention_mask == 1), "The Input can not be Padded"

        input_embds = self.language_modal.get_input_embeddings()(input_ids)

        ### Converting Images Processed by the paligemma Processor into the Contextualized Embeddings by the Vision Encoder.
        selected_image_feature = self.vision_tower(pixel_values.to(input_embds.dtype))
        ### Converting the Contextualized Embedding by the Vision Encoder to the same dimension as input of the Transformer Decoder by a Linear Layer.
        image_feature = self.multi_modal_projector(selected_image_feature)

        ### Replacing the Placeholder tokens <image> with the feature created by the Vision Encoder
        input_embds, attention_mask, position_ids = self._merge_input_ids_with_image_features(image_feature, input_embds,input_ids, attention_mask, kV_Cache)

        outputs = self.language_modal(
            attention_mask=attention_mask,
            position_ids=position_ids,
            input_embds=input_embds,
            kV_Cache=kV_Cache
        )
        return outputs