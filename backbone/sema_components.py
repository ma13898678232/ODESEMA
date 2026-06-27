import torch
from torch import nn
from torch.nn import functional as F
import math

from backbone.ode_fuc import WeightODEFunc
from utils.ode_weight import pack_adapter_weights, unpack_adapter_weights


class Adapter(nn.Module):
    def __init__(self,
                 config=None,
                 adapter_id=None,
                 d_model=None,
                 bottleneck=None,
                 dropout=0.0,
                 init_option="bert",
                 adapter_scalar="1.0",
                 adapter_layernorm_option="in"):
        super().__init__()
        self.adapter_id = adapter_id
        self.n_embd = config.d_model if d_model is None else d_model
        self.down_size = config.attn_bn if bottleneck is None else bottleneck

        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = None
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(self.down_size, self.n_embd)

        self.dropout = dropout
        if init_option == "bert":
            raise NotImplementedError
        elif init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
                nn.init.zeros_(self.up_proj.weight)
                nn.init.zeros_(self.down_proj.bias)
                nn.init.zeros_(self.up_proj.bias)

    def forward(self, x):
        if self.adapter_layernorm_option == 'in':
            x = self.adapter_layer_norm_before(x)

        down = self.down_proj(x)
        down = self.non_linear_func(down)
        output = self.up_proj(down)
        return output

try:
    from torchdiffeq import odeint
except ImportError:
    odeint = None
from backbone.ode_fuc import set_task_state

class NeuralODEAdapter(nn.Module):

    def __init__(self, base_adapter, state_dim=3, hidden_dim=256, solver='rk4'):
        super().__init__()
        self.adapter = base_adapter                
        self.solver = solver


        with torch.no_grad():
            W0 = pack_adapter_weights(self.adapter)         


        self.W_state = nn.Parameter(W0)
        self.dim = W0.numel()


        from backbone.ode_fuc import WeightODEFunc
        if odeint is None:
            raise ImportError("NeuralODEAdapter requires torchdiffeq. Install torchdiffeq or use ablation_variant='no_ode'.")
        self.ode_func = WeightODEFunc(
            dim=self.dim,
            state_dim=state_dim,
            hidden_dim=hidden_dim
        )


    def forward(self, x):
        unpack_adapter_weights(self.W_state, self.adapter)
        return self.adapter(x)

    def evolve_between_tasks(self, task_state_vec, t0, t1, solver=None):



        if task_state_vec.dim() > 1:
            task_state_vec = task_state_vec.squeeze(0)

        task_state_vec = task_state_vec.to(
            device=self.W_state.device,
            dtype=self.W_state.dtype
        )


        set_task_state(task_state_vec)


        t = torch.tensor([t0, t1], device=self.W_state.device, dtype=self.W_state.dtype)


                                     
        W_traj = odeint(
            self.ode_func,                                  
            self.W_state,                 
            t,                          
            method=solver or self.solver
        )                                 

        W_new = W_traj[-1]               


        with torch.no_grad():
            self.W_state.copy_(W_new)


class LatentODEAdapter(nn.Module):
    def __init__(self, base_adapter, state_dim=3, hidden_dim=256, latent_dim=64, solver='rk4'):
        super().__init__()
        self.adapter = base_adapter
        self.solver = solver

        with torch.no_grad():
            W0 = pack_adapter_weights(self.adapter)

        self.W_state = nn.Parameter(W0)
        self.dim = W0.numel()
        self.Z_state = nn.Parameter(torch.zeros(latent_dim))

        if odeint is None:
            raise ImportError("LatentODEAdapter requires torchdiffeq. Install torchdiffeq or use ablation_variant='no_ode'.")

        from backbone.ode_fuc import LatentODEFunc
        self.ode_func = LatentODEFunc(
            latent_dim=latent_dim,
            state_dim=state_dim,
            hidden_dim=hidden_dim
        )
        self.decoder = nn.Linear(latent_dim, self.dim)
        nn.init.zeros_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

    def forward(self, x):
        unpack_adapter_weights(self.W_state, self.adapter)
        return self.adapter(x)

    def evolve_between_tasks(self, task_state_vec, t0, t1, solver=None):
        if task_state_vec.dim() > 1:
            task_state_vec = task_state_vec.squeeze(0)

        task_state_vec = task_state_vec.to(
            device=self.Z_state.device,
            dtype=self.Z_state.dtype
        )
        set_task_state(task_state_vec)

        t = torch.tensor([t0, t1], device=self.Z_state.device, dtype=self.Z_state.dtype)
        Z_traj = odeint(
            self.ode_func,
            self.Z_state,
            t,
            method=solver or self.solver
        )
        Z_new = Z_traj[-1]
        delta_W = self.decoder(Z_new)

        with torch.no_grad():
            self.Z_state.copy_(Z_new)
            self.W_state.add_(delta_W)


class StaticAdapter(nn.Module):
    def __init__(self, base_adapter):
        super().__init__()
        self.adapter = base_adapter

    def forward(self, x):
        return self.adapter(x)

    def evolve_between_tasks(self, task_state_vec, t0, t1, solver='rk4'):
        return

class AE(nn.Module):
    """
    增强版 AE:
    1. 多尺度卷积 MultiScaleConv
    2. Self-Attention 捕获全局漂移
    3. 对抗扰动 FGSM 提升 RD 检测灵敏度
    4. Batch-level reconstruction (更稳定)
    保持 compute_reconstruction_loss 接口不变：返回 [B]
    """

    def __init__(self, config):
        super(AE, self).__init__()
        self.input_dim = config.d_model
        self.rd_dim = config.rd_dim
        self.config = config
        self.rd_ablation_stage = getattr(config, "rd_ablation_stage", "full_enhanced_rd")
        if self.rd_ablation_stage == "full":
            self.rd_ablation_stage = "full_enhanced_rd"
        self.use_multiscale_conv = self.rd_ablation_stage in [
            "multiscale_conv",
            "self_attention",
            "adversarial_rd",
            "full_enhanced_rd",
        ]
        self.use_self_attention = self.rd_ablation_stage in [
            "self_attention",
            "adversarial_rd",
            "full_enhanced_rd",
        ]
        self.use_adversarial_rd = self.rd_ablation_stage in [
            "adversarial_rd",
            "full_enhanced_rd",
        ]
        self.adv_epsilon = getattr(config, "rd_adv_epsilon", 0.01)
        self.adv_weight = getattr(config, "rd_adv_weight", 0.5)

                           
        if self.use_multiscale_conv:
            self.conv1 = nn.Conv1d(self.input_dim, self.input_dim, kernel_size=1)
            self.conv3 = nn.Conv1d(self.input_dim, self.input_dim, kernel_size=3, padding=1)
            self.conv5 = nn.Conv1d(self.input_dim, self.input_dim, kernel_size=5, padding=2)

                                         
        self.encoder = nn.Linear(self.input_dim, self.rd_dim)
        if self.use_self_attention:
            self.attn = nn.MultiheadAttention(embed_dim=self.rd_dim, num_heads=4, batch_first=True)

                       
        self.decoder = nn.Sequential(
            nn.Linear(self.rd_dim, self.input_dim),
            nn.ReLU(),
            nn.Linear(self.input_dim, self.input_dim)
        )

        self.weight_initialize()

    def forward(self, x):
                      
        B, L, C = x.shape

                         
        if self.use_multiscale_conv:
            x_t = x.transpose(1, 2)               
            x = self.conv1(x_t) + self.conv3(x_t) + self.conv5(x_t)         
            x = x.transpose(1, 2)               

                        
        z = self.encoder(x)                  

                                  
        if self.use_self_attention:
            z, _ = self.attn(z, z, z)

                      
        recon = self.decoder(z)             
        return recon

    def compute_reconstruction_loss(self, x):
        """
        RD 不参与梯度，不需要 autograd。
        直接纯 MSE（batch-level）。
        """
        x_clean = x.detach()
        recon = self.forward(x_clean)             
        mse = F.mse_loss(recon, x_clean, reduction='none')             
        mse = mse.mean(dim=(1, 2))         

        if self.use_adversarial_rd:
            with torch.enable_grad():
                adv_x = x_clean.clone().detach().requires_grad_(True)
                adv_recon = self.forward(adv_x)
                adv_seed_loss = F.mse_loss(adv_recon, adv_x)
                grad = torch.autograd.grad(
                    adv_seed_loss,
                    adv_x,
                    retain_graph=False,
                    create_graph=False,
                    only_inputs=True,
                )[0]
            perturbed_x = (x_clean + self.adv_epsilon * grad.sign()).detach()
            perturbed_recon = self.forward(perturbed_x)
            adv_mse = F.mse_loss(perturbed_recon, perturbed_x, reduction='none')
            adv_mse = adv_mse.mean(dim=(1, 2))
            mse = mse + self.adv_weight * adv_mse

                               
        rd = (mse - mse.mean()) / (mse.std() + 1e-6)

        return rd

    def weight_initialize(self):
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.encoder.weight, a=math.sqrt(5))
            nn.init.zeros_(self.encoder.bias)
            for m in self.decoder:
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                    nn.init.zeros_(m.bias)


class SimpleAE(nn.Module):
    def __init__(self, config):
        super(SimpleAE, self).__init__()
        self.input_dim = config.d_model
        self.rd_dim = config.rd_dim
        self.encoder = nn.Linear(self.input_dim, self.rd_dim)
        self.decoder = nn.Linear(self.rd_dim, self.input_dim)
        self.weight_initialize()

    def forward(self, x):
        z = F.relu(self.encoder(x))
        return self.decoder(z)

    def compute_reconstruction_loss(self, x):
        x = x.detach()
        recon = self.forward(x)
        mse = F.mse_loss(recon, x, reduction='none')
        return mse.mean(dim=(1, 2))

    def weight_initialize(self):
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.encoder.weight, a=math.sqrt(5))
            nn.init.zeros_(self.encoder.bias)
            nn.init.kaiming_uniform_(self.decoder.weight, a=math.sqrt(5))
            nn.init.zeros_(self.decoder.bias)


class Records:
    """
    优化版 RD 记录器：
    - 使用 EMA（指数滑动平均）更新均值和方差
    - 对异常值鲁棒（MAD 机制）
    - 前期样本不足时使用简单统计
    - 不改变原 SEMA 接口
    """
    def __init__(self, max_len=500, ema_alpha=0.1):
        self._max_len = max_len
        self._curr_len = 0
        self.record = torch.zeros(self._max_len)

                
        self.alpha = ema_alpha

                     
        self._mean = None
        self._var = None

        self.updating = True

    @property
    def length(self):
        return self._curr_len

    @property
    def mean(self):
        if self._mean is None:
            return torch.tensor(0.0)
        return self._mean

    @property
    def stddev(self):
        if self._var is None:
            return torch.tensor(1.0)
        return torch.sqrt(self._var + 1e-6)

    def add_record(self, v):
        if not self.updating:
            return

        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().flatten()

        v_len = len(v)

                                       
                     
                                       
        if self._curr_len < self._max_len:
            place_left = self._max_len - self._curr_len
            if v_len <= place_left:
                self.record[self._curr_len:self._curr_len + v_len] = v
                self._curr_len += v_len
            else:
                    
                self.record[self._curr_len:] = v[:place_left]
                self._curr_len = self._max_len
        else:
                       
            self.record = torch.cat([self.record, v])[-self._max_len:]
            self._curr_len = self._max_len

                      
        data = self.record[:self._curr_len]

                                       
                                   
                                       
        if self._curr_len < 20:
            self._mean = data.mean()
            self._var = data.var(unbiased=False) + 1e-6
            return

                                               
        new_val = data[-1]

        if self._mean is None:
            self._mean = new_val
        else:
            self._mean = self.alpha * new_val + (1 - self.alpha) * self._mean

                                               
        if self._var is None:
            self._var = torch.tensor(1.0)
        else:
            diff = new_val - self._mean
            self._var = self.alpha * (diff * diff) + (1 - self.alpha) * self._var

                                                       
        median = data.median()
        mad = torch.median(torch.abs(data - median)) + 1e-6
        robust_std = 1.4826 * mad                 

                                 
        ema_std = torch.sqrt(self._var + 1e-6)
        mixed_std = 0.7 * ema_std + 0.3 * robust_std

        self._var = mixed_std * mixed_std


class SimpleRecords:
    def __init__(self, max_len=500):
        self._max_len = max_len
        self._curr_len = 0
        self.record = torch.zeros(self._max_len)
        self.updating = True

    @property
    def length(self):
        return self._curr_len

    @property
    def mean(self):
        if self._curr_len == 0:
            return torch.tensor(0.0)
        return self.record[:self._curr_len].mean()

    @property
    def stddev(self):
        if self._curr_len <= 1:
            return torch.tensor(1.0)
        return self.record[:self._curr_len].std(unbiased=False) + 1e-6

    def add_record(self, v):
        if not self.updating:
            return

        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().flatten()

        if len(v) >= self._max_len:
            self.record = v[-self._max_len:].clone()
            self._curr_len = self._max_len
            return

        data = torch.cat([self.record[:self._curr_len], v])[-self._max_len:]
        self.record[:len(data)] = data
        self._curr_len = len(data)
