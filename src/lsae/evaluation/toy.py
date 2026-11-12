"""Evaluation of a transcoder on the toy model of T5.

Besides L0 and error per layer, three questions the reading rule needs answered:

- Replacement accuracy: run the transcoder as the model (layer 1's latents read the stream
  the transcoder itself produced) and compare its output with the true one.
- The ablation test: remove layer 1's latents from that replacement. In the real model,
  removing the second layer leaves 12 of 16 inputs right (the output is always 0). A
  transcoder whose first-layer latents write the answer directly keeps all 16.
- Which second-layer latents fire, on how many inputs, whether one fires exactly when the
  true AND neuron does, and how much of what it reads is the intermediate values e to h.
"""

import torch

from lsae import toy as toy_model


@torch.no_grad()
def evaluate_toy(toy, transcoder) -> dict:
    if transcoder.cfg.activation.kind != "jumprelu":
        raise ValueError("the toy evaluation runs the transcoder layer by layer, which needs a per-latent threshold")
    batch = toy.batch()
    labels = toy.labels()
    y_hat, acts = transcoder.reconstruct(batch.x_in)
    scale = transcoder.out_scale[None, :, None]
    mse = ((y_hat - batch.x_tgt) / scale).pow(2).sum(-1).mean(0)

    def latents(layer: int, stream: torch.Tensor) -> torch.Tensor:
        z = (stream / transcoder.in_scale[layer]) @ transcoder.W_enc[layer].T
        if transcoder.cfg.bias:
            z = z + transcoder.b_enc[layer]
        return z * (z > transcoder.threshold[layer])

    def bias(layer: int) -> torch.Tensor:
        return transcoder.b_dec[layer] if transcoder.cfg.bias else 0.0

    # the replacement model: layer 1 reads what the transcoder wrote, not the true stream
    stream0 = batch.x_in[:, 0]
    a0 = latents(0, stream0)
    out0 = (a0 @ transcoder.W_dec[0][:, 0] + bias(0)) * transcoder.out_scale[0]
    a1 = latents(1, stream0 + out0)
    from_first = a0 @ transcoder.W_dec[0][:, 1] if transcoder.cfg.cross_layer else torch.zeros_like(out0)
    from_second = a1 @ transcoder.W_dec[1][:, 0]

    def output(with_second: bool) -> torch.Tensor:
        total = from_first + (from_second if with_second else 0.0) + bias(1)
        return (total * transcoder.out_scale[1])[:, toy_model.I]

    accuracy = float(((output(True) > 0.5) == labels).float().mean())
    ablated = float(((output(False) > 0.5) == labels).float().mean())
    own, crossed = from_second[labels, toy_model.I].sum().item(), from_first[labels, toy_model.I].sum().item()
    share = own / (own + crossed) if abs(own + crossed) > 1e-9 else 0.0

    features = []
    for index in (a1 != 0).any(0).nonzero().flatten().tolist():
        fires = a1[:, index] != 0
        weight = transcoder.W_enc[1, index]
        reads = weight[toy_model.INTERMEDIATES].pow(2).sum() / weight.pow(2).sum().clamp_min(1e-12)
        features.append({"index": index, "fires_on": int(fires.sum()), "matches_and": bool(torch.equal(fires, labels)),
                         "fires_only_on_true_cases": bool((fires & ~labels).sum() == 0),
                         "reads_intermediates": float(reads)})
    matches = abs(ablated - toy.ablated_accuracy()) < 1e-9
    return {
        "l0_per_layer": (acts != 0).sum(-1).float().mean(0).tolist(),
        "mse_per_layer": mse.tolist(),
        "replacement_accuracy": accuracy,
        "ablated_accuracy": ablated,
        "model_ablated_accuracy": toy.ablated_accuracy(),
        "ablation_matches_model": matches,
        "layer1_share_of_output": share,
        "layer1_features": features,
        "layer1_faithful": bool(matches and any(f["matches_and"] for f in features)),
    }
