import sys
import logging
import copy
import torch
from utils import factory
from utils.data_manager import DataManager
from utils.toolkit import count_parameters
from utils.tiny_analysis import init_tiny_analysis, update_tiny_analysis, export_tiny_analysis
from utils.deepspeed_utils import is_deepspeed_enabled, get_local_rank, init_distributed_if_needed
import os
import numpy as np


def train(args):
    seed_list = copy.deepcopy(args["seed"])
    device = copy.deepcopy(args["device"])

    for seed in seed_list:
        args["seed"] = seed
        args["device"] = device
        _train(args)


def _train(args):

    init_cls = 0 if args ["init_cls"] == args["increment"] else args["init_cls"]
    logs_name = "logs/{}/{}/{}/{}".format(args["model_name"],args["dataset"], init_cls, args['increment'])
    logfilename = "logs/{}/{}/{}/{}/{}_{}_{}".format(
        args["model_name"],
        args["dataset"],
        init_cls,                  
        args["increment"],                         
        args["prefix"],                   
        args["seed"],
        args["backbone_type"]
    )
        
    if not os.path.exists(logs_name):
        os.makedirs(logs_name)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[
            logging.FileHandler(filename=logfilename + ".log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    _set_random(args["seed"])
    _set_device(args)
    print_args(args)

    data_manager = DataManager(
        args["dataset"],
        args["shuffle"],
        args["seed"],
        args["init_cls"],
        args["increment"],
        args,
    )
    
    args["nb_classes"] = data_manager.nb_classes              
    args["nb_tasks"] = data_manager.nb_tasks
    model = factory.get_model(args["model_name"], args)

    cnn_curve, nme_curve = {"top1": [], "top5": []}, {"top1": [], "top5": []}
    cnn_matrix, nme_matrix = [], []
    tiny_analysis = init_tiny_analysis(args)

    for task in range(data_manager.nb_tasks):
        logging.info("All params: {}".format(count_parameters(model._network)))
        logging.info(
            "Trainable params: {}".format(count_parameters(model._network, True))
        )
        model.incremental_train(data_manager)
        cnn_accy, nme_accy = model.eval_task()
        model.after_task()
        
        if nme_accy is not None:
            logging.info("CNN: {}".format(cnn_accy["grouped"]))
            logging.info("NME: {}".format(nme_accy["grouped"]))

            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]    
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            nme_keys = [key for key in nme_accy["grouped"].keys() if '-' in key]
            nme_values = [nme_accy["grouped"][key] for key in nme_keys]
            nme_matrix.append(nme_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top5"].append(cnn_accy["top5"])

            nme_curve["top1"].append(nme_accy["top1"])
            nme_curve["top5"].append(nme_accy["top5"])

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top5 curve: {}".format(cnn_curve["top5"]))
            logging.info("NME top1 curve: {}".format(nme_curve["top1"]))
            logging.info("NME top5 curve: {}\n".format(nme_curve["top5"]))

            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            print('Average Accuracy (NME):', sum(nme_curve["top1"])/len(nme_curve["top1"]))

            logging.info("Average Accuracy (CNN): {}".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
            logging.info("Average Accuracy (NME): {}".format(sum(nme_curve["top1"])/len(nme_curve["top1"])))
            _log_cl_metrics("CNN", cnn_matrix, model._network, sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            _log_cl_metrics("NME", nme_matrix, model._network, sum(nme_curve["top1"])/len(nme_curve["top1"]))
            update_tiny_analysis(
                tiny_analysis,
                task,
                cnn_matrix,
                cnn_accy["top1"],
                model._network,
                _get_model_rd_summary(model),
            )
        else:
            logging.info("No NME accuracy.")
            logging.info("CNN: {}".format(cnn_accy["grouped"]))

            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top5"].append(cnn_accy["top5"])

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top5 curve: {}\n".format(cnn_curve["top5"]))

            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            logging.info("Average Accuracy (CNN): {} \n".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
            _log_cl_metrics("CNN", cnn_matrix, model._network, sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            update_tiny_analysis(
                tiny_analysis,
                task,
                cnn_matrix,
                cnn_accy["top1"],
                model._network,
                _get_model_rd_summary(model),
            )

    export_tiny_analysis(tiny_analysis)


def _compute_cl_metrics(acc_matrix):
    if len(acc_matrix) == 0:
        return None

    nb_tasks = len(acc_matrix)
    matrix = np.full((nb_tasks, nb_tasks), np.nan)
    for row_idx, row in enumerate(acc_matrix):
        row = np.asarray(row, dtype=float)
        matrix[row_idx, : len(row)] = row

    final_seen_acc = matrix[nb_tasks - 1, :nb_tasks]
    final_avg_acc = np.around(np.nanmean(final_seen_acc), decimals=2)

    metrics = {
        "accuracy_matrix": np.around(matrix, decimals=2).tolist(),
        "final_avg_acc": final_avg_acc,
        "forgetting": 0.0,
        "bwt": 0.0,
    }
    if nb_tasks == 1:
        return metrics

    previous_tasks = slice(0, nb_tasks - 1)
    previous_rows = matrix[: nb_tasks - 1, previous_tasks]
    final_previous_acc = matrix[nb_tasks - 1, previous_tasks]
    diagonal_acc = np.diag(matrix)[: nb_tasks - 1]

    forgetting = np.nanmax(previous_rows, axis=0) - final_previous_acc
    bwt = final_previous_acc - diagonal_acc
    metrics["forgetting"] = np.around(np.nanmean(forgetting), decimals=2)
    metrics["bwt"] = np.around(np.nanmean(bwt), decimals=2)
    return metrics


def _get_model_rd_summary(model):
    if hasattr(model, "get_last_rd_summary"):
        return model.get_last_rd_summary()
    return {"mean": None, "std": None, "max": None, "count": 0}


def _unwrap_network(network):
    return network.module if hasattr(network, "module") else network


def _count_expanded_adapters(network):
    network = _unwrap_network(network)
    expanded_adapters = 0
    expandable_modules = 0

    for module in network.modules():
        if hasattr(module, "adapters") and hasattr(module, "num_adapters"):
            expandable_modules += 1
            expanded_adapters += max(0, int(module.num_adapters) - 1)

    if expandable_modules == 0:
        return "-"
    return expanded_adapters


def _compute_parameter_stats(network):
    network = _unwrap_network(network)
    return {
        "trainable_params": count_parameters(network, True),
        "final_params": count_parameters(network),
        "expanded_adapters": _count_expanded_adapters(network),
    }


def _get_ablation_info(network):
    network = _unwrap_network(network)
    for module in network.modules():
        if hasattr(module, "config") and hasattr(module.config, "ablation_variant"):
            start_layer = getattr(module.config, "adapt_start_layer", None)
            end_layer = getattr(module.config, "adapt_end_layer", None)
            if start_layer is None or end_layer is None:
                adapt_layers = "-"
            elif start_layer == end_layer:
                adapt_layers = str(start_layer + 1)
            else:
                adapt_layers = "{}-{}".format(start_layer + 1, end_layer + 1)
            return {
                "ablation_variant": getattr(module.config, "ablation_variant", "full"),
                "rd_ablation_stage": getattr(module.config, "rd_ablation_stage", "full_enhanced_rd"),
                "ode_design": getattr(module.config, "ode_design", "full_weight"),
                "ode_solver": getattr(module.config, "ode_solver", "rk4"),
                "adapt_layers": adapt_layers,
            }
    return {
        "ablation_variant": "-",
        "rd_ablation_stage": "-",
        "ode_design": "-",
        "ode_solver": "-",
        "adapt_layers": "-",
    }


def _log_cl_metrics(name, acc_matrix, network, average_acc=None):
    metrics = _compute_cl_metrics(acc_matrix)
    if metrics is None:
        return
    param_stats = _compute_parameter_stats(network)
    ablation_info = _get_ablation_info(network)

    logging.info("{} accuracy matrix: {}".format(name, metrics["accuracy_matrix"]))
    logging.info(
        "{} Parameter summary: Trainable Params={}, Final Params={}, Expanded Adapters={}".format(
            name,
            param_stats["trainable_params"],
            param_stats["final_params"],
            param_stats["expanded_adapters"],
        )
    )
    if average_acc is not None:
        logging.info(
            "{} CL summary: Variant={}, Layers={}, RD Stage={}, ODE Design={}, ODE Solver={}, Trainable Params={}, Final Params={}, Expanded Adapters={}, AA={}, FA={}, Forgetting={}, BWT={}".format(
                name,
                ablation_info["ablation_variant"],
                ablation_info["adapt_layers"],
                ablation_info["rd_ablation_stage"],
                ablation_info["ode_design"],
                ablation_info["ode_solver"],
                param_stats["trainable_params"],
                param_stats["final_params"],
                param_stats["expanded_adapters"],
                np.around(average_acc, decimals=2),
                metrics["final_avg_acc"],
                metrics["forgetting"],
                metrics["bwt"],
            )
        )
    logging.info("{} Final Average Accuracy: {}".format(name, metrics["final_avg_acc"]))
    logging.info("{} Forgetting: {}".format(name, metrics["forgetting"]))
    logging.info("{} BWT: {}".format(name, metrics["bwt"]))


def _set_device(args):
    if is_deepspeed_enabled(args):
        init_distributed_if_needed(args)
        local_rank = get_local_rank(args)
        if torch.cuda.is_available() and local_rank >= 0:
            args["device"] = [torch.device("cuda:{}".format(local_rank))]
        elif torch.cuda.is_available():
            args["device"] = [torch.device("cuda:0")]
        else:
            args["device"] = [torch.device("cpu")]
        return

    device_type = args["device"]
    gpus = []

    for device in device_type:
        if device == -1:
            device = torch.device("cpu")
        else:
            device = torch.device("cuda:{}".format(device))

        gpus.append(device)

    args["device"] = gpus


def _set_random(seed=1):
    torch.manual_seed(seed)                    
    torch.cuda.device(seed)             
    torch.cuda.manual_seed_all(seed)             
    torch.backends.cudnn.deterministic = True                   
    torch.backends.cudnn.benchmark = False                   


def print_args(args):
    for key, value in args.items():
        logging.info("{}: {}".format(key, value))
