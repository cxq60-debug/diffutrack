import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .mdm import MotionDiffusionModule
from .tpcl import TPCLBatchLoss


def train_mdm(mdm, dataloader, num_epochs=50, lr=1e-4, device="cpu", verbose=True):
    mdm = mdm.to(device)
    mdm.train()
    optimizer = torch.optim.AdamW(mdm.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    losses = []
    for epoch in range(num_epochs):
        epoch_loss, count = 0.0, 0
        for batch in dataloader:
            history = batch["history"].to(device)
            target = batch["target"].to(device)
            mask = batch.get("mask")
            if mask is not None:
                mask = mask.to(device)
            loss = mdm.compute_loss(target, history, history_mask=mask)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdm.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            count += 1
        scheduler.step()
        avg = epoch_loss / max(count, 1)
        losses.append(avg)
        if verbose and (epoch + 1) % 10 == 0:
            print(f"  [MDM] Epoch {epoch+1}/{num_epochs} Loss: {avg:.6f}")
    return {"losses": losses}


def train_tpcl_with_images(encoder, dataloader, gamma=0.10, tau=0.07,
                           num_epochs=50, lr=1e-4, device="cpu", verbose=True):
    encoder = encoder.to(device)
    encoder.train()
    loss_fn = TPCLBatchLoss(gamma=gamma, tau=tau)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    losses = []
    for epoch in range(num_epochs):
        epoch_loss, count = 0.0, 0
        for batch in dataloader:
            images = batch["image"].to(device)
            ids = batch["identity_id"].to(device)
            ts = batch["timestamp"].to(device)
            embeddings = encoder(images)
            loss = loss_fn(embeddings, ids, ts)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            count += 1
        scheduler.step()
        avg = epoch_loss / max(count, 1)
        losses.append(avg)
        if verbose and (epoch + 1) % 10 == 0:
            print(f"  [TPCL] Epoch {epoch+1}/{num_epochs} Loss: {avg:.6f}")
    return {"losses": losses}


def train_tpcl_with_boxes(encoder, dataloader, gamma=0.10, tau=0.07,
                          num_epochs=50, lr=1e-4, device="cpu", verbose=True):
    encoder = encoder.to(device)
    encoder.train()
    loss_fn = TPCLBatchLoss(gamma=gamma, tau=tau)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    losses = []
    for epoch in range(num_epochs):
        epoch_loss, count = 0.0, 0
        for batch in dataloader:
            features = batch["features"].to(device)
            ids = batch["identity_id"].to(device)
            ts = batch["timestamp"].to(device)
            embeddings = encoder(features)
            loss = loss_fn(embeddings, ids, ts)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            count += 1
        scheduler.step()
        avg = epoch_loss / max(count, 1)
        losses.append(avg)
        if verbose and (epoch + 1) % 10 == 0:
            print(f"  [TPCL] Epoch {epoch+1}/{num_epochs} Loss: {avg:.6f}")
    return {"losses": losses}
