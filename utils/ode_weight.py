import torch


def pack_adapter_weights(adapter):
    """
    adapter.down: Linear(d_model, bottleneck)
    adapter.up:   Linear(bottleneck, d_model)
    """
    w_down = adapter.down_proj.weight.data.flatten()
    w_up   = adapter.up_proj.weight.data.flatten()
    W_flat = torch.cat([w_down, w_up], dim=0)         
    return W_flat


def unpack_adapter_weights(W_flat, adapter):
    """
    把一维向量 W_flat 写回 adapter 的 weight
    """
    num_down = adapter.down_proj.weight.numel()
    w_down_flat = W_flat[:num_down]
    w_up_flat   = W_flat[num_down:]

    w_down = w_down_flat.view_as(adapter.down_proj.weight.data)
    w_up   = w_up_flat.view_as(adapter.up_proj.weight.data)

    adapter.down_proj.weight.data.copy_(w_down)
    adapter.up_proj.weight.data.copy_(w_up)
