import logging
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
import math
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from utils.inc_net import SEMAVitNet
from models.base import BaseLearner
from utils.toolkit import tensor2numpy
from backbone.sema_block import SEMAModules
from utils.deepspeed_utils import is_deepspeed_enabled, initialize_engine, get_world_size, get_rank

num_workers = 8


class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._network = SEMAVitNet(args, True)
        self.batch_size = args["batch_size"]
        self.init_lr = args["init_lr"]

        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0005
        self.min_lr = args["min_lr"] if args["min_lr"] is not None else 1e-8
        self.args = args
        self._last_rd_summary = {"mean": None, "std": None, "max": None, "count": 0}
        self.use_deepspeed = is_deepspeed_enabled(args)
        self._ds_engine = None
        self._train_sampler = None
        self._detect_sampler = None
        self._debugged_zero_test_acc = False

    def after_task(self):
        self._known_classes = self._total_classes

    def incremental_train(self, data_manager):
        self._cur_task += 1
        if self._cur_task == 0:
            self._network.fc = nn.Linear(768, data_manager.nb_classes)
            nn.init.kaiming_uniform_(self._network.fc.weight, a=math.sqrt(5))
            nn.init.zeros_(self._network.fc.bias)

        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))

        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train", mode="train",
        )
        self.train_dataset = train_dataset
        self.data_manager = data_manager
        self._train_sampler = self._build_distributed_sampler(train_dataset, shuffle=True)
        self.train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size,
            shuffle=self._train_sampler is None, sampler=self._train_sampler,
            num_workers=num_workers
        )

        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes),
            source="test", mode="test"
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=self.batch_size,
            shuffle=False, num_workers=num_workers
        )

        train_dataset_for_protonet = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train", mode="test",
        )
        train_protonet_sampler = self._build_distributed_sampler(train_dataset_for_protonet, shuffle=True)
        self.train_loader_for_protonet = DataLoader(
            train_dataset_for_protonet, batch_size=self.batch_size,
            shuffle=train_protonet_sampler is None, sampler=train_protonet_sampler,
            num_workers=num_workers
        )

        if len(self._multiple_gpus) > 1 and not self.use_deepspeed:
            print('Multiple GPUs')
            self._network = nn.DataParallel(self._network, self._multiple_gpus)

        self._train(self.train_loader, self.test_loader)

        if len(self._multiple_gpus) > 1 and not self.use_deepspeed:
            self._network = self._network.module

                                                                  
                   
                                                                  
    def _train(self, train_loader, test_loader):
        self._network.to(self._device)

        if self._cur_task == 0:
                                                          
            total_params = sum(p.numel() for p in self._network.parameters())
            print(f'{total_params:,} total parameters.')
            total_trainable_params = sum(
                p.numel() for p in self._network.parameters() if p.requires_grad
            )
            print(f'{total_trainable_params:,} training parameters.')

            self._train_new(train_loader, test_loader)

        else:
                                                       
            for module in self._network.backbone.modules():
                if isinstance(module, SEMAModules):
                    module.detecting_outlier = True

            detect_sampler = self._build_distributed_sampler(train_loader.dataset, shuffle=True)
            detect_loader = DataLoader(
                train_loader.dataset,
                batch_size=self.args["detect_batch_size"],
                shuffle=detect_sampler is None,
                sampler=detect_sampler,
                num_workers=num_workers
            )

            added = self._detect_outlier(detect_loader, train_loader, test_loader, 0)

            for module in self._network.backbone.modules():
                if isinstance(module, SEMAModules):
                    module.detecting_outlier = False

                                                         
            if added == 0:
                self.update_optimizer_and_scheduler(num_epoch=self.args['func_epoch'], lr=self.init_lr)

                task_state_func = self._init_train(
                    self.args['func_epoch'], train_loader, test_loader,
                    self.optimizer, self.scheduler, phase='func'
                )

                self._evolve_adapters(task_state_func)

                                             
        for module in self._network.backbone.modules():
            if isinstance(module, SEMAModules):
                module.end_of_task_training()

                                                                  
                                 
                                                                  
    def _train_new(self, train_loader, test_loader):
                         
        self.update_optimizer_and_scheduler(num_epoch=self.args['func_epoch'], lr=self.init_lr)
        task_state_func = self._init_train(
            self.args['func_epoch'], train_loader, test_loader,
            self.optimizer, self.scheduler, phase='func'
        )

                       
        self.update_rd_optimizer_and_scheduler(num_epoch=self.args['rd_epoch'], lr=self.args['rd_lr'])
        if self.rd_optimizer is None:
            task_state_rd = None
        else:
            task_state_rd = self._init_train(
                self.args['rd_epoch'], train_loader, test_loader,
                self.rd_optimizer, self.rd_scheduler, phase='rd'
            )

                               
        task_state = task_state_rd if task_state_rd is not None else task_state_func

                                         
        self._evolve_adapters(task_state)

                                                                  
                            
                                                                  
    def _detect_outlier(self, detect_loader, train_loader, test_loader, added):
        is_added = False
        self._set_sampler_epoch(detect_loader, self._cur_task)
        for i, (_, inputs, targets) in enumerate(detect_loader):
            inputs, targets = inputs.to(self._device), targets.to(self._device)
            model_outcome = self._network(inputs)
            added_record = model_outcome["added_record"]

            if sum(added_record) > 0:
                added += 1
                is_added = True

                for module in self._network.backbone.modules():
                    if isinstance(module, SEMAModules):
                        module.detecting_outlier = False

                self._train_new(train_loader, test_loader)

                for module in self._network.backbone.modules():
                    if isinstance(module, SEMAModules):
                        module.detecting_outlier = True

                for module in self._network.backbone.modules():
                    if isinstance(module, SEMAModules):
                        module.freeze_functional()
                        module.freeze_rd()
                        module.reset_newly_added_status()

        if is_added:
            return self._detect_outlier(detect_loader, train_loader, test_loader, added)
        else:
            return added

                                                                  
                                      
                                          
                                                                  
    def _init_train(self, total_epoch, train_loader, test_loader, optimizer, scheduler, phase='func'):
        prog_bar = tqdm(range(total_epoch))

        rd_list = []                         
        phase_rd_list = []

        for _, epoch in enumerate(prog_bar):
            self._set_sampler_epoch(train_loader, epoch)
            self._active_model().train()
            losses = 0.0
            correct, total = 0.0, 0

            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                outcome = self._active_model()(inputs)

                logits = outcome["logits"]
                logits = logits[:, :self._total_classes]
                if self._cur_task > 0:
                    logits[:, :self._known_classes] = -float('inf')

                                             
                if "rd_loss" in outcome and outcome["rd_loss"] is not None:
                    detached_rd = outcome["rd_loss"].detach().cpu()
                    rd_list.append(detached_rd)
                    phase_rd_list.append(detached_rd)

                                                            
                policy_loss = outcome.get("policy_loss", None)

                                               
                if phase == "func":
                          
                    loss = F.cross_entropy(logits, targets)

                elif phase == "rd":
                                
                    rd_loss = outcome["rd_loss"]
                    loss = rd_loss

                                                  
                    if policy_loss is not None:
                        lambda_policy = self.args.get("lambda_policy", 0.1)
                        loss = loss + lambda_policy * policy_loss

                if self._ds_engine is not None:
                    self._ds_engine.backward(loss)
                    self._ds_engine.step()
                else:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).sum().item()
                total += len(targets)

            if scheduler is not None and self._ds_engine is None:
                scheduler.step()

            train_acc = 0.0 if total == 0 else np.around(correct * 100 / total, decimals=2)
            test_acc = self._compute_accuracy(self._active_model(), test_loader)
            if test_acc == 0.0 and not self._debugged_zero_test_acc:
                self._log_eval_debug(test_loader)
                self._debugged_zero_test_acc = True
            info = "{} Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                phase,
                self._cur_task,
                epoch + 1,
                total_epoch,
                losses / len(train_loader),
                train_acc,
                test_acc,
            )
            prog_bar.set_description(info)

        logging.info(info)
        self._last_rd_summary = self._summarize_rd_scores(phase_rd_list)

                                                          
        if len(rd_list) == 0:
            return None

        rds = torch.stack([r.flatten() for r in rd_list]).float().to(self._device)
        mean_rd = rds.mean()
        std_rd = rds.std()
        max_rd = rds.max()
        task_state = torch.stack([mean_rd, std_rd, max_rd], dim=0)       

        return task_state

    def _summarize_rd_scores(self, rd_list):
        if len(rd_list) == 0:
            return {"mean": None, "std": None, "max": None, "count": 0}

        flat = torch.cat([rd.flatten() for rd in rd_list]).float()
        return {
            "mean": float(flat.mean().item()),
            "std": float(flat.std(unbiased=False).item()) if flat.numel() > 1 else 0.0,
            "max": float(flat.max().item()),
            "count": int(flat.numel()),
        }

    def get_last_rd_summary(self):
        return self._last_rd_summary

    def _build_distributed_sampler(self, dataset, shuffle=True):
        if not self.use_deepspeed or get_world_size() <= 1:
            return None
        return DistributedSampler(
            dataset,
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=shuffle,
            drop_last=False,
        )

    def _set_sampler_epoch(self, loader, epoch):
        sampler = getattr(loader, "sampler", None)
        if isinstance(sampler, DistributedSampler):
            sampler.set_epoch(epoch)

    def _active_model(self):
        return self._ds_engine if self._ds_engine is not None else self._network

                                                                  
          
                                                                  
    def _eval_cnn(self, loader):
        eval_model = self._active_model()
        eval_model.eval()
        y_pred, y_true = [], []
        for _, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outcome = eval_model(inputs)
                logits = outcome["logits"]
                outputs = logits[:, :self._total_classes]
            predicts = torch.topk(
                outputs, k=self.topk, dim=1, largest=True, sorted=True
            )[1]
            y_pred.append(predicts.cpu().numpy())
            y_true.append(targets.cpu().numpy())

        return np.concatenate(y_pred), np.concatenate(y_true)

    def _compute_accuracy(self, model, loader):
        model = self._active_model()
        model.eval()
        correct, total = 0.0, 0
        for i, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outcome = model(inputs)
                logits = outcome["logits"]
                outputs = logits[:, :self._total_classes]
            predicts = torch.max(outputs, dim=1)[1]
            correct += (predicts.cpu() == targets).sum().item()
            total += len(targets)

        return 0.0 if total == 0 else np.around(correct * 100 / total, decimals=2)

    def _log_eval_debug(self, loader):
        model = self._active_model()
        model.eval()
        try:
            _, inputs, targets = next(iter(loader))
        except StopIteration:
            logging.info("Eval debug: empty test loader.")
            return

        inputs = inputs.to(self._device)
        with torch.no_grad():
            outcome = model(inputs)
            logits = outcome["logits"]
            outputs = logits[:, :self._total_classes]
            predicts = torch.max(outputs, dim=1)[1].cpu()

        logging.info(
            "Eval debug: total_classes={}, batch_size={}, target_min={}, target_max={}, pred_min={}, pred_max={}, first_targets={}, first_preds={}".format(
                self._total_classes,
                len(targets),
                int(targets.min().item()) if len(targets) > 0 else None,
                int(targets.max().item()) if len(targets) > 0 else None,
                int(predicts.min().item()) if len(predicts) > 0 else None,
                int(predicts.max().item()) if len(predicts) > 0 else None,
                targets[:10].tolist(),
                predicts[:10].tolist(),
            )
        )

                                                                  
                     
                                                                  
    def update_optimizer_and_scheduler(self, num_epoch=20, lr=None):
        lr = self.args["init_lr"] if lr is None else lr
        func_params = [
            p for n, p in self._network.named_parameters()
            if ('functional' in n or 'router' in n or 'fc' in n) and p.requires_grad
        ]
        if self.args['optimizer'] == 'sgd':
            self.optimizer = optim.SGD(
                func_params, momentum=0.9, lr=lr,
                weight_decay=self.args["weight_decay"]
            )
        elif self.args['optimizer'] == 'adam':
            self.optimizer = optim.AdamW(
                func_params, lr=lr,
                weight_decay=self.args["weight_decay"]
            )

        min_lr = self.args['min_lr'] if self.args['min_lr'] is not None else 1e-8
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=num_epoch, eta_min=min_lr
        )
        self._setup_deepspeed_engine("func", self.optimizer, self.scheduler)

    def update_rd_optimizer_and_scheduler(self, num_epoch=20, lr=None):
        lr = self.args["rd_lr"] if lr is None else lr
        rd_params = [
            p for n, p in self._network.named_parameters()
            if ('rd' in n or 'policy' in n) and p.requires_grad
        ]
        if len(rd_params) == 0:
            self.rd_optimizer = None
            self.rd_scheduler = None
            self._ds_engine = None
            return
        if self.args['optimizer'] == 'sgd':
            self.rd_optimizer = optim.SGD(
                rd_params, momentum=0.9, lr=lr,
                weight_decay=self.args["weight_decay"]
            )
        elif self.args['optimizer'] == 'adam':
            self.rd_optimizer = optim.AdamW(
                rd_params, lr=lr,
                weight_decay=self.args["weight_decay"]
            )

        min_lr = self.args['min_lr'] if self.args['min_lr'] is not None else 1e-8
        self.rd_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.rd_optimizer, T_max=num_epoch, eta_min=min_lr
        ) if self.rd_optimizer else None
        self._setup_deepspeed_engine("rd", self.rd_optimizer, self.rd_scheduler)

    def _setup_deepspeed_engine(self, phase, optimizer, scheduler):
        self._ds_engine = None
        if not self.use_deepspeed:
            return

        self._network.to(self._device)
        self._ds_engine, ds_optimizer, ds_scheduler = initialize_engine(
            self.args,
            self._network,
            optimizer=optimizer,
            lr_scheduler=scheduler,
        )
        if phase == "func":
            self.optimizer = ds_optimizer
            self.scheduler = ds_scheduler
        elif phase == "rd":
            self.rd_optimizer = ds_optimizer
            self.rd_scheduler = ds_scheduler

                                                                  
                
                                                                  
    def save_checkpoint(self, filename):
        state_dict = self._network.state_dict()
        save_dict = {}
        for k, v in state_dict.items():
            if 'adapter' in k or ('fc' in k and 'block' not in k):
                save_dict[k] = v
        torch.save(save_dict, "{}.pth".format(filename))

    def load_checkpoint(self, filename):
        self._network.load_state_dict(torch.load(filename), strict=False)

                                                                  
                                                
                                                                  
    def _evolve_adapters(self, task_state):
        if task_state is None:
            return

        nb_tasks = self.args["nb_tasks"]
        t0 = float(self._cur_task) / float(nb_tasks)
        t1 = float(self._cur_task + 1) / float(nb_tasks)

        for module in self._network.backbone.modules():
            if isinstance(module, SEMAModules):
                module.evolve_weights(task_state, t0, t1)
