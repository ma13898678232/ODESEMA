import torch
import torch.distributed as dist
from torch import nn
from typing import List
import copy
import logging
from backbone.sema_components import Adapter, AE, Records, NeuralODEAdapter, LatentODEAdapter, StaticAdapter, SimpleAE, SimpleRecords
import torch.nn.functional as F


device = 'cuda' if torch.cuda.is_available() else 'cpu'


def _sync_addition_criteria(addition_criteria, device):
    if not (dist.is_available() and dist.is_initialized()):
        return addition_criteria

    flag = torch.tensor(
        1 if addition_criteria else 0,
        device=device,
        dtype=torch.int,
    )
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())

class RDPolicyNet(nn.Module):
    """
    Meta-learning policy network
    输入: rd_stats [4] = [mean_z, max_z, min_z, std_z]
    输出: p_expand ∈ (0,1)
    """
    def __init__(self, rd_dim=4, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(rd_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, rd_stats):
        if rd_stats.dim() == 1:
            rd_stats = rd_stats.unsqueeze(0)         
        out = self.net(rd_stats)         
        return out.squeeze()             


class AdapterModule(nn.Module):
    def __init__(self, config, adapter_id, writer):
        super().__init__()
        self.config = config
        self.ablation_variant = getattr(config, "ablation_variant", "full")
        if self.ablation_variant == "no_enhanced_rd":
            self.config.rd_ablation_stage = "vanilla_rd"
        self.ode_design = getattr(config, "ode_design", "full_weight")
        self.ode_solver = getattr(config, "ode_solver", "rk4")


        base_adapter = Adapter(
            self.config,
            adapter_id,
            dropout=0.1,
            bottleneck=self.config.ffn_num,
            init_option=self.config.ffn_adapter_init_option,
            adapter_scalar=self.config.ffn_adapter_scalar,
            adapter_layernorm_option=self.config.ffn_adapter_layernorm_option,
        )


        if self.ablation_variant == "no_ode" or self.ode_design == "none":
            self.functional = StaticAdapter(base_adapter)
        elif self.ode_design == "latent_state":
            self.functional = LatentODEAdapter(
                base_adapter,
                state_dim=getattr(config, "ode_state_dim", 3),
                hidden_dim=getattr(config, "ode_hidden_dim", 256),
                latent_dim=getattr(config, "ode_latent_dim", 64),
                solver=self.ode_solver,
            )
        else:
            self.functional = NeuralODEAdapter(
                base_adapter,
                state_dim=getattr(config, "ode_state_dim", 3),
                hidden_dim=getattr(config, "ode_hidden_dim", 256),
                solver=self.ode_solver,
            )



        layer_id = int(adapter_id.split('.')[0])
        self.not_addition_layer = layer_id < config.adapt_start_layer or layer_id > config.adapt_end_layer
        if self.not_addition_layer:
            self.rd = None
        else:
            self.rd = AE(self.config)

        self.activation = nn.ReLU()
        self.newly_added = True
        self.adapter_id = adapter_id
        self.writer = writer
        rd_stage = getattr(config, "rd_ablation_stage", "full_enhanced_rd")
        if self.ablation_variant == "no_enhanced_rd" or rd_stage != "full_enhanced_rd":
            self.rd_loss_record = SimpleRecords(max_len=config.buffer_size)
        else:
            self.rd_loss_record = Records(max_len=config.buffer_size)


    @torch.no_grad()
    def evolve_weights(self, task_state_vec, t0, t1):

        if self.not_addition_layer:
            return         


        self.functional.evolve_between_tasks(task_state_vec, t0, t1)

    def forward(self, x):
        func_out = self.functional(x)

        if self.not_addition_layer:
            rd_loss = torch.tensor(0.).to(device)
            return func_out, rd_loss, torch.zeros_like(rd_loss).to(device)
        else:
            rd_loss = self.rd.compute_reconstruction_loss(x)

        z_score = self.get_z_score_deviation(rd_loss)

        if self.training:
            self.add_z_score_record(rd_loss)

        return func_out, rd_loss, z_score

           
    def get_z_score_deviation(self, rd_loss):
        mean, stddev = self.rd_loss_record.mean, self.rd_loss_record.stddev

        if not self.rd_loss_record.length > 2:
            return torch.zeros_like(rd_loss).to(device)

        if stddev is None or stddev < 1e-6:
            return torch.zeros_like(rd_loss).to(device)

        z_score = (rd_loss - mean) / (stddev + 1e-6)
        z_score = torch.abs(z_score)
        z_score = torch.nan_to_num(z_score, nan=0.0, posinf=0.0, neginf=0.0)
        return z_score

           
    def add_z_score_record(self, rd_loss):
        self.rd_loss_record.add_record(rd_loss.detach().cpu())


class SEMAModules(nn.Module):
    def __init__(self, config, layer_id, writer):
        super().__init__()
        self.adapters: List[Adapter] = nn.ModuleList()
        self.config = config
        self.ablation_variant = getattr(config, "ablation_variant", "full")
        self.use_learned_controller = self.ablation_variant not in [
            "no_learned_controller",
            "sema_style_threshold",
        ]
        self.use_expansion = self.ablation_variant != "no_expansion"
        self.act_func = nn.ReLU()
        self.layer_id = layer_id
        self.writer = writer
        self.newly_added = True
        self.added_for_task = True
        self.adapt_start_layer = config.adapt_start_layer
        self.adapt_end_layer = config.adapt_end_layer

                                     
        self.max_experts = getattr(config, "max_experts", 8)
        self.top_k = getattr(config, "top_k", 2)

                                     
        self.add_adapter(initialize=True)
        self.added_adapter = 0

                                       
        self.router = nn.Linear(config.d_model, self.max_experts).to(device)

                                         
        self.policy = None
        if self.use_learned_controller:
            self.policy = RDPolicyNet(
                rd_dim=4,
                hidden_dim=getattr(config, "rd_policy_hidden_dim", 32)
            )
        self.last_policy_loss = torch.tensor(0.0, device=device)


        self.detecting_outlier = False

    @property
    def num_adapters(self):
        return len(self.adapters)

    def add_adapter(self, initialize=False):
        adapter_id = f"{self.layer_id}.{len(self.adapters)}"
        new_adapter = AdapterModule(self.config, adapter_id, self.writer).to(device)
        self.newly_added = True
        self.added_for_task = True
        self.adapters.append(new_adapter)

        logging.info(f"Adapter {adapter_id} added at block {self.layer_id}")

                                
                        
                                
    def _route(self, x):
        logits = self.router(x.mean(dim=1))                    
        logits = logits + torch.randn_like(logits) * 1e-2
        valid_expert_num = len(self.adapters)
        logits = logits[:, :valid_expert_num]          

        K = min(self.top_k, valid_expert_num)
        topk_vals, topk_idx = torch.topk(logits, k=K, dim=1)
        topk_gate = torch.softmax(topk_vals, dim=1)

        return topk_idx, topk_gate

    def forward(self, x):
        rd_loss = torch.tensor(0.).to(device)
        added = False

        not_addition_layer = (
            self.layer_id < self.adapt_start_layer
            or self.layer_id > self.adapt_end_layer
        )

        if not_addition_layer:
            func_out, _, _ = self.adapters[-1](x)

        else:
            func_outs, rd_losses, z_scores = [], [], []
            for adapter in self.adapters:
                func_out, rd_l, z_score = adapter(x)
                func_outs.append(func_out)
                rd_losses.append(rd_l)
                z_scores.append(z_score)

            func_outs = torch.stack(func_outs)                
            rd_losses = torch.stack(rd_losses)
            z_scores = torch.stack(z_scores)

            base_rule = (
                    z_scores.mean(dim=1).min() > self.config.exp_threshold
                    and self.layer_id >= self.adapt_start_layer
                    and self.layer_id <= self.adapt_end_layer
                    and not self.added_for_task
                    and self.detecting_outlier
            )

            if self.use_learned_controller:
                last_z = z_scores[-1]
                mean_z = last_z.mean()
                max_z = last_z.max()
                min_z = last_z.min()
                std_z = last_z.std(unbiased=False) if last_z.numel() > 1 else torch.tensor(0., device=x.device)
                rd_stats = torch.stack([mean_z, max_z, min_z, std_z], dim=0)
                p_expand = self.policy(rd_stats)
                label = torch.tensor(1.0 if base_rule else 0.0, device=x.device)
                self.last_policy_loss = nn.BCELoss()(p_expand, label)
                threshold = getattr(self.config, "meta_threshold", 0.5)
                meta_ok = p_expand.item() > threshold
            else:
                self.last_policy_loss = torch.tensor(0.0, device=x.device)
                meta_ok = True

            addition_criteria = self.use_expansion and base_rule and meta_ok
            addition_criteria = _sync_addition_criteria(addition_criteria, x.device)

            if addition_criteria:
                self.add_adapter()
                out = {
                    "func_out": torch.zeros_like(func_outs[0]).to(device),
                    "rd_loss": torch.tensor(0.).to(device),
                    "policy_loss": self.last_policy_loss,
                    "added": True,
                }
                return out

            else:
                func_outs_be = func_outs.permute(1, 0, 2, 3)                
                topk_idx, topk_gate = self._route(x)
                B, E, L, C = func_outs_be.shape
                K = topk_idx.size(1)

                index = topk_idx.view(B, K, 1, 1).expand(B, K, L, C)
                selected = torch.gather(func_outs_be, dim=1, index=index)

                gate = topk_gate.view(B, K, 1, 1)
                func_out = (selected * gate).sum(dim=1)

                if self.adapters[-1].newly_added:
                    rd_loss = rd_losses[-1].mean()

        out = {"func_out": func_out, "rd_loss": rd_loss, "policy_loss": self.last_policy_loss,"added": added}
        return out

    def end_of_task_training(self):
        self.freeze_functional()
        self.freeze_rd()
        self.reset_newly_added_status()
        self.added_for_task = False

    def reset_newly_added_status(self):
        self.newly_added = False
        for adapter in self.adapters:
            adapter.newly_added = False

    def freeze_functional(self):
        for adapter in self.adapters:
            for param in adapter.functional.parameters():
                param.requires_grad = False
                param._grad = None

        for param in self.router.parameters():
            param.requires_grad = False
            param._grad = None

    def freeze_rd(self):
        for adapter in self.adapters:
            if adapter.rd is not None:
                for param in adapter.rd.parameters():
                    param.requires_grad = False
                    param._grad = None
                adapter.rd_loss_record.updating = False

                                                                
                                            
                                                                
    @torch.no_grad()
    def evolve_weights(self, task_state_vec, t0, t1):
        """
        在当前 task 结束后，对本 Block 的所有 Adapter 执行 ODE 演化。
        task_state_vec: Tensor([mean_rd, std_rd, max_rd])
        t0, t1: 当前任务所在的时间区间（如 0.2 → 0.3）
        """

                      
        if self.layer_id < self.adapt_start_layer or self.layer_id > self.adapt_end_layer:
            return

                                            
        if task_state_vec is None:
            return

                                                               
        for adapter in self.adapters:
            adapter.evolve_weights(task_state_vec, t0, t1)
