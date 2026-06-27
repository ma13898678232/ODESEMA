import torch
import torch.nn as nn


CURRENT_TASK_STATE = None

def set_task_state(state: torch.Tensor):
    """
    让 NeuralODEAdapter 可以把 task_state 写进来。
    """
    global CURRENT_TASK_STATE
    CURRENT_TASK_STATE = state


class WeightODEFunc(nn.Module):
    """
    对 adapter 权重 W 的 ODE: dW/dt = f(W, task_state, t)
    """
    def __init__(self, dim, state_dim=3, hidden_dim=256):
        super().__init__()
        self.dim = dim
        self.state_dim = state_dim

        self.net = nn.Sequential(
            nn.Linear(dim + state_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, t, W):
        global CURRENT_TASK_STATE
        assert CURRENT_TASK_STATE is not None, "CURRENT_TASK_STATE 未设置"

        t_vec = torch.tensor([t], device=W.device, dtype=W.dtype)

        inp = torch.cat([
            W,
            CURRENT_TASK_STATE.to(W.device, W.dtype),
            t_vec
        ], dim=0)

        return self.net(inp)


class LatentODEFunc(nn.Module):
    """
    对低维 latent state Z 的 ODE: dZ/dt = f(Z, task_state, t)
    """
    def __init__(self, latent_dim, state_dim=3, hidden_dim=256):
        super().__init__()
        self.latent_dim = latent_dim
        self.state_dim = state_dim

        self.net = nn.Sequential(
            nn.Linear(latent_dim + state_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, t, Z):
        global CURRENT_TASK_STATE
        assert CURRENT_TASK_STATE is not None, "CURRENT_TASK_STATE 未设置"

        t_vec = torch.tensor([t], device=Z.device, dtype=Z.dtype)
        inp = torch.cat([
            Z,
            CURRENT_TASK_STATE.to(Z.device, Z.dtype),
            t_vec
        ], dim=0)

        return self.net(inp)
