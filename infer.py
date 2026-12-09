"""Classify one session from a tensor of pre-extracted rPPG chunks."""

import argparse
import json

import torch

from model import ReMOTION


def load_model(path, *, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    required = ("mtde.mstb.proj.weight", "classifier.classifier.4.weight")
    if not isinstance(state, dict) or not all(key in state for key in required):
        raise ValueError("Expected a state dictionary saved from ReMOTION.state_dict().")
    encoder_weight, classifier_weight = (state[key] for key in required)
    model = ReMOTION(encoder_weight.shape[0], classifier_weight.shape[0])
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, chunks):
    model.eval()
    parameter = next(model.parameters())
    chunks = chunks.to(device=parameter.device, dtype=parameter.dtype)
    logits, attention = model(chunks)
    return logits.softmax(dim=0), attention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunks", help=".pt file containing an (N, 128) tensor")
    parser.add_argument("weights", help="File saved via torch.save(model.state_dict(), path)")
    args = parser.parse_args()
    chunks = torch.load(args.chunks, map_location="cpu", weights_only=True)
    if not isinstance(chunks, torch.Tensor):
        parser.error("chunks must contain a single PyTorch tensor")
    probabilities, attention = predict(load_model(args.weights), chunks)
    print(json.dumps({
        "class": probabilities.argmax().item(),
        "probabilities": probabilities.tolist(),
        "chunk_attention": attention.tolist(),
    }))


if __name__ == "__main__":
    main()
