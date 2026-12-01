import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from VAE_model import VAE
import Lora
import sys
import wandb
import anndata as ad

sys.path.append("..")
# from guided_diffusion.cell_datasets import load_data
# from guided_diffusion.cell_datasets_sapiens import load_data
# from guided_diffusion.cell_datasets_WOT import load_data
from guided_diffusion.cell_datasets_muris import load_data

torch.autograd.set_detect_anomaly(False)
import random

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def load_pretrained_with_gene_remap(autoencoder, enc_path, dec_path, gene_order_path,
                                    my_genes, use_gpu=False):
    loc = None if use_gpu else torch.device("cpu")
    enc_sd = torch.load(enc_path, map_location=loc)["state_dict"]
    dec_sd = torch.load(dec_path, map_location=loc)["state_dict"]

    pre_genes = pd.read_csv(gene_order_path, header=None, sep="\t")[0].tolist()
    pre_index = {}
    for i, g in enumerate(pre_genes):
        pre_index.setdefault(g.upper(), i)          # keep first on duplicates

    new_idx, old_idx = [], []
    for i, g in enumerate(my_genes):
        j = pre_index.get(g.upper())
        if j is not None:
            new_idx.append(i)
            old_idx.append(j)
    print(f"gene overlap: {len(new_idx)}/{len(my_genes)}")
    print(f"distinct pretrained genes used: {len(set(old_idx))}")
    new_idx, old_idx = torch.tensor(new_idx), torch.tensor(old_idx)
    n = len(my_genes)

    # encoder input layer: columns are genes. Missing genes start at zero.
    w = enc_sd["network.0.1.weight"]                     # [1024, n_pre]
    new_w = torch.zeros(w.shape[0], n, dtype=w.dtype)
    new_w[:, new_idx] = w[:, old_idx]
    enc_sd["network.0.1.weight"] = new_w

    # decoder output layer: rows are genes
    w, b = dec_sd["network.3.weight"], dec_sd["network.3.bias"]   # [n_pre, 1024], [n_pre]
    new_w = torch.zeros(n, w.shape[1], dtype=w.dtype)
    new_b = torch.zeros(n, dtype=b.dtype)
    new_w[new_idx], new_b[new_idx] = w[old_idx], b[old_idx]
    dec_sd["network.3.weight"], dec_sd["network.3.bias"] = new_w, new_b

    print(autoencoder.encoder.load_state_dict(enc_sd, strict=False))
    print(autoencoder.decoder.load_state_dict(dec_sd, strict=False))
    return new_idx, n

def prepare_vae(args, state_dict=None):
    """
    Instantiates autoencoder and dataset to run an experiment.
    """

    device = "cuda" if torch.cuda.is_available() else "cpu"

    datasets = load_data(
        data_dir=args["data_dir"],
        batch_size=args["batch_size"],
        train_vae=True,
    )

    autoencoder = VAE(
        num_genes=args["num_genes"],
        device=device,
        seed=args["seed"],
        loss_ae=args["loss_ae"],
        hidden_dim=128,
        decoder_activation=args["decoder_activation"],
    )
    
    if state_dict is not None:
        my_genes = ad.read_h5ad(args["data_dir"], backed="r").var_names.tolist()
        assert len(my_genes) == args["num_genes"], (len(my_genes), args["num_genes"])

        load_pretrained_with_gene_remap(
            autoencoder, state_dict["encoder"], state_dict["decoder"],
            state_dict["gene_order"], my_genes,
            use_gpu=(device == "cuda"),
        )
        autoencoder = Lora.apply_lora(autoencoder)

    params = [p for p in autoencoder.parameters() if p.requires_grad]
    autoencoder.optimizer_autoencoder = torch.optim.AdamW(
        params,
        lr=autoencoder.hparams["autoencoder_lr"],
        weight_decay=autoencoder.hparams["autoencoder_wd"],
    )

    total = sum(p.numel() for p in autoencoder.parameters())
    trainable = sum(p.numel() for p in params)
    print(f"trainable {trainable:,} / {total:,}")

    return autoencoder, datasets


def train_vae(args, return_model=False):
    """
    Trains a autoencoder
    """
    if args["state_dict"] is not None:
        filenames = {}
        checkpoint_path = {
            "encoder": os.path.join(
                args["state_dict"], filenames.get("model", "encoder.ckpt")
            ),
            "decoder": os.path.join(
                args["state_dict"], filenames.get("model", "decoder.ckpt")
            ),
            "gene_order": os.path.join(
                args["state_dict"], filenames.get("gene_order", "gene_order.tsv")
            ),
        }
        autoencoder, datasets = prepare_vae(args, checkpoint_path)
    else:
        autoencoder, datasets = prepare_vae(args)
   
    args["hparams"] = autoencoder.hparams

    start_time = time.time()
    for step in range(args["max_steps"]):

        genes, _ = next(datasets)

        minibatch_training_stats = autoencoder.train(genes)

        # if step % 1000 == 0:
        if len(minibatch_training_stats):
            avg_loss = 0
            for key, val in minibatch_training_stats.items():
                avg_loss += val
            avg_loss /= len(minibatch_training_stats)
            
            print('step ', step, 'loss ', avg_loss)
            wandb.log({"loss": avg_loss, "steps": step})

        ellapsed_minutes = (time.time() - start_time) / 60

        stop = ellapsed_minutes > args["max_minutes"] or (
            step == args["max_steps"] - 1
        )

        if ((step % args["checkpoint_freq"]) == 0 or stop):

            os.makedirs(args["save_dir"],exist_ok=True)
            torch.save(
                Lora.merged_state_dict(autoencoder),
                os.path.join(
                    args["save_dir"],
                    "model_seed={}_step={}.pt".format(args["seed"], step),
                ),
            )

            if stop:
                break
        
    if return_model:
        return autoencoder, datasets


def parse_arguments():
    """
    Read arguments if this script is called from a terminal.
    """

    parser = argparse.ArgumentParser(description="Finetune Scimilarity")
    # dataset arguments

    # parser.add_argument("--data_dir", type=str, default='/data1/lep/Workspace/guided-diffusion/data/tabula_muris/all.h5ad')
    parser.add_argument("--data_dir", type=str, default='../data/tabula_muris/all.h5ad')

    parser.add_argument("--loss_ae", type=str, default="mse")
    parser.add_argument("--decoder_activation", type=str, default="ReLU")

    # AE arguments                                             
    parser.add_argument("--local_rank", type=int, default=0)  
    parser.add_argument("--split_seed", type=int, default=1234)
    parser.add_argument("--num_genes", type=int, default=18996)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hparams", type=str, default="")

    # training arguments
    parser.add_argument("--max_steps", type=int, default=200000)

    parser.add_argument("--max_minutes", type=int, default=3000)

    parser.add_argument("--checkpoint_freq", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=128)

    parser.add_argument("--state_dict", type=str, default="../data/annotation_model_v1")  # if pretrain
    # parser.add_argument("--state_dict", type=str, default=None)   # if not pretrain

    parser.add_argument("--save_dir", type=str, default='../output/ae_checkpoint/muris_AE')
    parser.add_argument("--sweep_seeds", type=int, default=200)
    return dict(vars(parser.parse_args()))


if __name__ == "__main__":
    torch.cuda.synchronize()
    start_time = time.perf_counter()

    seed_everything(1234)
    wandb.init(project="scDiffusion", name="lora-autoencoder-training")
    train_vae(parse_arguments())

    torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - start_time

    num_gpus = torch.cuda.device_count()
    total_gpu_hours = (elapsed_seconds / 3600) * num_gpus

    print(f"Total GPU Hours across {num_gpus} GPU(s): {total_gpu_hours:.4f}")