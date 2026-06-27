                                                                                                                                                                                  
                                                                                                                                                                                  
                                                                                                                                                                                  
import json
import argparse
from datetime import datetime
from trainer import train
from eval import eval

def main():
    parsed_args = setup_parser().parse_args()
    cli_args = vars(parsed_args)
    param = load_json(parsed_args.config)
    args = cli_args                                           
    args.update(param)                           
    if cli_args.get("deepspeed", False):
        args["use_deepspeed"] = True
    if cli_args.get("local_rank", -1) != -1:
        args["local_rank"] = cli_args["local_rank"]
    if not args["eval"]:
        train(args)
    else:
        eval(args)

def load_json(setting_path):
    with open(setting_path) as data_file:
        param = json.load(data_file)
    return param

def setup_parser():
    parser = argparse.ArgumentParser(description='Reproduce of multiple pre-trained incremental learning algorthms.')
    parser.add_argument('--config', type=str, default='./exps/sema_inr_10task.json',
                        help='Json file of settings.')
    parser.add_argument('--eval', type=bool, default=False)
    parser.add_argument('--deepspeed', action='store_true',
                        help='Enable DeepSpeed training backend.')
    parser.add_argument('--local_rank', type=int, default=-1,
                        help='Local rank passed by DeepSpeed launcher.')
    return parser

if __name__ == '__main__':
    main()
