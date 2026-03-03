#### 1. fix_query_key_value_ordering

```python
def fix_query_key_value_ordering(self, mixed_qkvz, mixed_ba):
        # mixed_qkvz: (sq, key_dim * 2 + value_dim * 2)
        # mixed_ba: (sq, num_v_heads * 2)
        
        new_tensor_shape_qkvz = mixed_qkvz.size()[:-1] + (
            self.num_k_heads // self.attn_tp_size,
            (
                self.head_k_dim
                + self.head_k_dim
                + (self.head_v_dim + self.head_v_dim)
                * self.num_v_heads
                // self.num_k_heads
            ),
        )
        new_tensor_shape_ba = mixed_ba.size()[:-1] + (
            self.num_k_heads // self.attn_tp_size,
            2 * self.num_v_heads // self.num_k_heads,
        )

        mixed_qkvz = mixed_qkvz.view(*new_tensor_shape_qkvz)
        mixed_ba = mixed_ba.view(*new_tensor_shape_ba)
        # mixed_qkvz: (sq, num_k_heads, head_k_dim + head_k_dim + 
        #               num_v_heads / num_k_heads * 2 * head_v_dim)
        # mixed_ba:   (sq, num_k_heads, 2 * num_v_heads / num_k_heads)

        split_arg_list_qkvz = [
            self.head_k_dim,
            self.head_k_dim,
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
        ]
        split_arg_list_ba = [
            self.num_v_heads // self.num_k_heads,
            self.num_v_heads // self.num_k_heads,
        ]
        
        (query, key, value, z) = torch.split(mixed_qkvz, split_arg_list_qkvz, dim=2)
        # query: (sq, num_k_heads, head_k_dim)
        # key:   (sq, num_k_heads, head_k_dim)
        # value: (sq, num_k_heads, num_v_heads / num_k_heads * head_v_dim)
        # z:     (sq, num_k_heads, num_v_heads / num_k_heads * head_v_dim)
        (b, a) = torch.split(mixed_ba, split_arg_list_ba, dim=2)
        # b:     (sq, num_k_heads, num_v_heads / num_k_heads)
        # a:     (sq, num_k_heads, num_v_heads / num_k_heads)

        value = value.reshape(value.size(0), -1, self.head_v_dim)
        z = z.reshape(z.size(0), -1, self.head_v_dim)
        b = b.reshape(b.size(0), self.num_v_heads // self.attn_tp_size)
        a = a.reshape(a.size(0), self.num_v_heads // self.attn_tp_size)
        
        # query: (sq, num_k_heads, head_k_dim)
        # key:   (sq, num_k_heads, head_k_dim)
        # value: (sq, num_v_heads, head_v_dim)
        # z:     (sq, num_v_heads, head_v_dim)
        # b:     (sq, num_v_heads)
        # a:     (sq, num_v_heads)
        return query, key, value, z, b, a
```

#### 2. Pre Causal Conv1d

```python
query, key, value = map(lambda x: x.reshape(x.shape[0], -1), (query, key, value))
# query: (sq, num_k_heads * head_k_dim)
# key:   (sq, num_k_heads * head_k_dim)
# value: (sq, num_v_heads * head_v_dim)
mixed_qkv = torch.cat((query, key, value), dim=-1)
# mixed_qkv: (sq, num_k_heads * head_k_dim + num_k_heads * head_k_dim + num_v_heads * head_v_dim)
```

#### 3. Post Causal Conv1d

```python
beta = b.sigmoid()
g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
if self.num_v_heads // self.num_k_heads > 1:
        query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=1)
        key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=1)

# query: (sq, num_v_heads, head_k_dim)
# key:   (sq, num_v_heads, head_k_dim)
# value: (sq, num_v_heads, head_v_dim)
# beta:  (sq, num_v_heads)
# g:     (sq, num_v_heads)
```

#### 4. recurrent_gated_delta_rule

```python
def torch_recurrent_gated_delta_rule(
    query, # (b, sq, num_v_heads, head_k_dim)
    key,   # (b, sq, num_v_heads, head_k_dim)
    value, # (b, sq, num_v_heads, head_v_dim)
    g,     # (b, sq, num_v_heads)
    beta,  # (b, sq, num_v_heads)
    initial_state, output_final_state, use_qk_l2norm_in_kernel=False
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    # query, # (b, num_v_heads, sq, head_k_dim)
    # key,   # (b, num_v_heads, sq, head_k_dim)
    # value, # (b, num_v_heads, sq, head_v_dim)
    # g,     # (b, num_v_heads, sq)
    # beta,  # (b, num_v_heads, sq)

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(batch_size, num_heads, sequence_length, v_head_dim).to(value)
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        # q_t:     # (b, num_v_heads, head_k_dim)
        # k_t:     # (b, num_v_heads, head_k_dim)
        # v_t:     # (b, num_v_heads, head_v_dim)
        # g_t:     # (b, num_v_heads, 1, 1)
        # beta_t:  # (b, num_v_heads, 1)
        # last_recurrent_state: # (b, num_v_heads, head_k_dim, head_v_dim)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        # kv_mem:  # (b, num_v_heads, head_v_dim)
        delta = (v_t - kv_mem) * beta_t
        # delta:   # (b, num_v_heads, head_v_dim)
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        # core_attn_out: # (b, num_v_heads, sq, head_v_dim)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state
```

#### 5. chunk_gated_delta_rule

```python
def torch_chunk_gated_delta_rule(
    query, # (b, sq, num_v_heads, head_k_dim)
    key,   # (b, sq, num_v_heads, head_k_dim)
    value, # (b, sq, num_v_heads, head_v_dim)
    g,     # (b, sq, num_v_heads)
    beta,  # (b, sq, num_v_heads)
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    # query, # (b, num_v_heads, sq, head_k_dim)
    # key,   # (b, num_v_heads, sq, head_k_dim)
    # value, # (b, num_v_heads, sq, head_v_dim)
    # g,     # (b, num_v_heads, sq)
    # beta,  # (b, num_v_heads, sq)

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    # query:  (b, num_v_heads, sq / chunk_size, chunk_size, head_k_dim)
    # key:    (b, num_v_heads, sq / chunk_size, chunk_size, head_k_dim)
    # value:  (b, num_v_heads, sq / chunk_size, chunk_size, head_v_dim)
    # k_beta: (b, num_v_heads, sq / chunk_size, chunk_size, head_k_dim)
    # v_beta: (b, num_v_heads, sq / chunk_size, chunk_size, head_v_dim)
    # g:      (b, num_v_heads, sq / chunk_size, chunk_size)
    # mask:   (chunk_size, chunk_size) # A matrix where the upper-right triangular part is True.
    #                                    tensor([[ True,  True,  True,  True,  True],
    #                                            [False,  True,  True,  True,  True],
    #                                            [False, False,  True,  True,  True],
    #                                            [False, False, False,  True,  True],
    #                                            [False, False, False, False,  True]])

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    # for each chunk
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state
```
