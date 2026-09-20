
import torch
import triton
import triton.language as tl

class FlashAttentionTorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        ctx.Bq = 16
        ctx.Bk = 16
        ctx.d = Q.shape[-1]
        
        O = torch.empty_like(Q)
        L = torch.empty(Q.shape[0], Q.shape[1], device=Q.device, dtype=Q.dtype)
        
        for batch_index in range(Q.shape[0]):
            Qb, Kb, Vb = Q[batch_index], K[batch_index], V[batch_index]
            for qi in range(0, len(Qb), ctx.Bq):
                Q_tile = Qb[qi:qi+ctx.Bq]
                O_tile = torch.zeros_like(Q_tile)
                l_tile = torch.zeros_like(Q_tile[:, 0])
                m_tile = torch.full_like(Q_tile[:, 0], -torch.inf)
                for kj in range(0, len(Kb), ctx.Bk):
                    K_tile, V_tile = Kb[kj:kj+ctx.Bk], Vb[kj:kj+ctx.Bk]
                    
                    S_tile: torch.Tensor = Q_tile @ K_tile.T / (ctx.d ** 0.5) # [Bq, Bk]
                    m_new_tile = torch.max(m_tile, S_tile.max(dim=-1)[0])
                    P_tile = torch.exp(S_tile - m_new_tile[:, None])
                    l_tile = torch.exp(m_tile - m_new_tile) * l_tile + P_tile.sum(dim=-1)
                    O_tile = torch.exp(m_tile - m_new_tile)[:, None] * O_tile + P_tile @ V_tile
                    m_tile = m_new_tile
                    
                O_tile = (1 / l_tile)[:, None] * O_tile
                l_tile = m_tile + l_tile.log()    

                O[batch_index, qi:qi+ctx.Bq] = O_tile
                L[batch_index, qi:qi+ctx.Bq] = l_tile

        ctx.save_for_backward(L, Q, K, V, O)
        
        return O

@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr
):
    # Program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    Q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
    
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )
    
    # accums
    m = tl.full((Q_TILE_SIZE,), -torch.inf, dtype=tl.float32)
    l = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    O = tl.zeros(Q.shape, dtype=tl.float32)
    
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    
    # iterate tiles
    for i in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        K = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        V = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")
        
        S = tl.dot(Q, K.T) * scale
        
        # causal masking
        if is_causal:
            q_range = tl.arange(0, Q_TILE_SIZE) + query_tile_index * Q_TILE_SIZE
            k_range = tl.arange(0, K_TILE_SIZE) + i * K_TILE_SIZE
            mask = tl.where(q_range[:, None] >= k_range[None, :], 0, -1e6)
            S += mask
        
        m_new = tl.maximum(m, tl.max(S, axis=-1))
        P = tl.exp(S - m_new[:, None])
        l = tl.exp(m - m_new) * l + P.sum(axis=-1)
        O = tl.exp(m - m_new)[:, None] * O
        O = tl.dot(P.to(V.dtype), V, acc=O)
        m = m_new
        
        # advance
        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))
        
    O = (1 / l)[:, None] * O
    l = m + l.log()
    
    # store
    tl.store(O_block_ptr, O.to(Q.dtype), boundary_check=(0, 1))
    tl.store(L_block_ptr, l, boundary_check=(0,))



class FlashAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        
        ctx.Q_TILE_SIZE = 16
        ctx.K_TILE_SIZE = 16
        ctx.scale = 1 / Q.shape[-1] ** 0.5
        ctx.is_causal = is_causal
        
        O = torch.empty_like(Q)
        L = torch.empty(Q.shape[0], Q.shape[1], device=Q.device, dtype=Q.dtype)
        
        flash_fwd_kernel[(triton.cdiv(Q.shape[1], ctx.Q_TILE_SIZE), Q.shape[0])](
            Q, K, V, O, L,
            Q.stride(0), Q.stride(1), Q.stride(2),
            K.stride(0), K.stride(1), K.stride(2),
            V.stride(0), V.stride(1), V.stride(2),
            O.stride(0), O.stride(1), O.stride(2),
            L.stride(0), L.stride(1),
            Q.shape[1], K.shape[1], ctx.scale, Q.shape[-1],
            ctx.Q_TILE_SIZE, ctx.K_TILE_SIZE, is_causal
        )
        
        ctx.save_for_backward(L, Q, K, V, O)
        
        return O

    @staticmethod
    @torch.compile
    def backward(ctx, grad_out):
        L, Q, K, V, O = ctx.saved_tensors
        
        D = (O * grad_out).sum(dim=-1, keepdims=True)
        
        S = torch.einsum("bsd,btd->bst", Q, K) * ctx.scale
        if ctx.is_causal:
           S += torch.triu(torch.full_like(S, -torch.inf), diagonal=1)
        
        P = torch.exp(S - L[:, :, None])
        
        grad_V = torch.einsum("bst,bsd->btd", P, grad_out)
        grad_P = torch.einsum("bsd,btd->bst", grad_out, V)
        grad_S = P * (grad_P - D)
        
        grad_Q = torch.einsum("bst,btd->bsd", grad_S, K) * ctx.scale
        grad_K = torch.einsum("bst,bsd->btd", grad_S, Q) * ctx.scale
        return grad_Q, grad_K, grad_V, None
