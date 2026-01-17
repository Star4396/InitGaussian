import argparse
import numpy as np
import random
import torch

from omegaconf import OmegaConf

from trainer import Trainer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="/home/lab929/ynr/InitGaussian/configs/init.yaml", help="path to the yaml config file")
    parser.add_argument("--gpu", type=str, default="2")
    parser.add_argument("--prompt", required=True, help="prompt to generate")
    args, extras = parser.parse_known_args()

    # load config
    opt = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_cli(extras))
    if "gpu_id" not in opt:
        opt.gpu_id = args.gpu
    opt.prompt = args.prompt

    # set seed
    seed = opt.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # train
    trainer = Trainer(opt)
    trainer.train(opt.iters)