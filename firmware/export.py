"""Export the AgriWorld GRU world model to an int8-quantized binary + meta for MicroPython.

Usage:
    python export.py [checkpoint.pt] [--device-dir DIR]

Writes into device/ :
  - weights/model.bin   packed int8 weights + fp32 scales/biases (little-endian)
  - meta.py             constants, normalization, demo state, planner config

Also verifies the int8 numpy port against the fp32 PyTorch model over a 10-step
rollout and prints the demo day-ahead table (int8 vs fp32) the device will show.
"""

import argparse
import os
import struct

import numpy as np
import torch

CKPT = "/Users/apple/Documents/code/python/pytorch-research/agriworld/results/world_model.pt"
DEVICE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "device")

N_FEAT = 11
N_TGT = 4
HIDDEN = 128
LAYERS = 2
TGT_IDX = [0, 1, 5, 4]  # swc, depletion, stress, biomass (feature indices)

OFF_WIH0 = 0
OFF_WHH0 = 4224
OFF_WIH1 = 53376
OFF_WHH1 = 102528
OFF_FC = 151680
SIZE_INT8 = 152192
OFF_SCALES = SIZE_INT8
OFF_BIASES = SIZE_INT8 + 1540 * 4
FC_BIAS_OFFSET = OFF_BIASES + 1536 * 4

BIAS_IH0, BIAS_HH0, BIAS_IH1, BIAS_HH1 = 0, 384, 768, 1152  # float index into bias block

# Demo scenario: real simulated maize day 134 (seed 10, no-irrigation policy), dry hot spell
STATE0 = (0.179565, 72.952411, 757.178606, 0.821473, 1595.443302, 0.682161)
FORECAST = [(22.13, 31.51, 5.01, 11.73),
            (22.33, 31.68, 2.34, 11.76),
            (22.54, 31.85, 1.69, 11.79),
            (22.75, 32.01, 0.00, 11.82),
            (22.95, 32.18, 2.67, 11.85),
            (23.15, 32.34, 1.03, 11.87),
            (23.35, 32.50, 0.72, 11.89)]
ACTUAL_NEXT = (0.1816, 73.3, 0.7680, 1625.6)  # simulator truth for day+1
ACTION_GRID = (0.0, 10.0, 20.0, 30.0, 40.0)
HORIZON = 3
WATER_COST = 0.01
FC, WP, TAW_MM = 0.30, 0.12, 180.0
RAW_MM = 99.0  # readily-available water = p_fraction * TAW (0.55 * 180)
T_BASE, GDD_EM, GDD_SIL, GDD_MAT = 10.0, 100.0, 900.0, 1500.0


def quantize_rowwise(W):
    """Return (Wq int8 [out,in], scales fp32 [out])."""
    out, inn = W.shape
    Wq = np.zeros((out, inn), dtype=np.int8)
    scales = np.zeros(out, dtype=np.float32)
    for j in range(out):
        row = W[j]
        m = np.max(np.abs(row))
        if m < 1e-12:
            scales[j] = 1.0
            continue
        s = m / 127.0
        scales[j] = s
        Wq[j] = np.clip(np.rint(row / s), -128, 127).astype(np.int8)
    return Wq, scales


def gru_step_numpy(x, h, wih_q, whh_q, sih, shh, bih, bhh):
    """Single GRU cell step with int8 weights + per-row scale dequant. Mirrors PyTorch gate order r,z,n."""
    H = h.shape[0]
    gx = np.zeros(3 * H, dtype=np.float32)
    gh = np.zeros(3 * H, dtype=np.float32)
    for j in range(3 * H):
        gx[j] = sih[j] * np.dot(wih_q[j].astype(np.float32), x) + bih[j]
        gh[j] = shh[j] * np.dot(whh_q[j].astype(np.float32), h) + bhh[j]
    r = 1.0 / (1.0 + np.exp(-(gx[:H] + gh[:H])))
    z = 1.0 / (1.0 + np.exp(-(gx[H:2 * H] + gh[H:2 * H])))
    n = np.tanh(gx[2 * H:] + r * gh[2 * H:])
    return (1.0 - z) * n + z * h


def model_step(state, wd, irr, qs, bih, fc_w, fc_b, mean, std):
    """Run both int8-numpy and fp32-torch one-step transitions; return (int8 pred, fp32 pred)."""
    feat = np.array([state[0], state[1], state[2], state[3], state[4], state[5],
                     wd[0], wd[1], wd[2], wd[3], irr], dtype=np.float32)
    xf = (feat - mean) / std
    h1 = gru_step_numpy(xf, np.zeros(HIDDEN, dtype=np.float32), qs[0][0], qs[1][0],
                        qs[0][1], qs[1][1], bih[0], bih[1])
    h2 = gru_step_numpy(h1, np.zeros(HIDDEN, dtype=np.float32), qs[2][0], qs[3][0],
                        qs[2][1], qs[3][1], bih[2], bih[3])
    pred_n = np.dot(fc_w.astype(np.float32), h2) + fc_b
    pred = pred_n * (std[TGT_IDX]) + mean[TGT_IDX]
    pred[3] += state[4]
    pred[0] = min(FC, max(WP, pred[0]))
    pred[1] = max(0.0, pred[1])
    pred[2] = min(1.0, max(0.0, pred[2]))
    pred[3] = max(0.0, pred[3])
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=CKPT)
    ap.add_argument("--device-dir", default=DEVICE_DIR)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"]
    mean = np.asarray(ck["norm"][0], dtype=np.float32)
    std = np.asarray(ck["norm"][1], dtype=np.float32)
    print(f"loaded {args.ckpt}: hidden={ck['hidden']} layers={ck['layers']}")

    names = ["gru.weight_ih_l0", "gru.weight_hh_l0", "gru.weight_ih_l1", "gru.weight_hh_l1"]
    ws = [sd[n].numpy() for n in names]
    qs = [quantize_rowwise(w) for w in ws]
    fc_w = sd["fc.weight"].numpy()
    fc_b = sd["fc.bias"].numpy()
    bih = [sd["gru.bias_ih_l0"].numpy(), sd["gru.bias_hh_l0"].numpy(),
           sd["gru.bias_ih_l1"].numpy(), sd["gru.bias_hh_l1"].numpy()]

    with open(os.path.join(args.device_dir, "weights", "model.bin"), "wb") as f:
        for (wq, _sc) in qs:
            f.write(wq.astype(np.int8).tobytes())
        fc_q, fc_sc = quantize_rowwise(fc_w)
        f.write(fc_q.astype(np.int8).tobytes())
        scales = np.concatenate([s for _, s in qs] + [fc_sc], axis=0).astype(np.float32)
        f.write(scales.tobytes())
        f.write(np.concatenate(bih, axis=0).astype(np.float32).tobytes())
        f.write(fc_b.astype(np.float32).tobytes())
    print(f"wrote model.bin ({os.path.getsize(os.path.join(args.device_dir, 'weights', 'model.bin'))} bytes)")

    # ---------------- int8 vs fp32 verification (both layers) ----------------
    model = torch.nn.GRU(N_FEAT, HIDDEN, LAYERS, batch_first=True)
    model.load_state_dict({k: torch.tensor(v) for k, v in zip(
        ["weight_ih_l0", "weight_hh_l0", "weight_ih_l1", "weight_hh_l1",
         "bias_ih_l0", "bias_hh_l0", "bias_ih_l1", "bias_hh_l1"], ws + bih)})
    model.eval()
    rng = np.random.RandomState(0)
    x = rng.randn(10, N_FEAT).astype(np.float32) * 0.5
    h1 = np.zeros(HIDDEN, dtype=np.float32)
    h2 = np.zeros(HIDDEN, dtype=np.float32)
    h1t = torch.zeros(LAYERS, 1, HIDDEN)
    max_err = 0.0
    for t in range(10):
        h1 = gru_step_numpy(x[t], h1, qs[0][0], qs[1][0], qs[0][1], qs[1][1], bih[0], bih[1])
        h2 = gru_step_numpy(h1, h2, qs[2][0], qs[3][0], qs[2][1], qs[3][1], bih[2], bih[3])
        _, h1t = model(torch.tensor(x[t][None, None, :]), h1t)
        err = max(np.abs(h1 - h1t[0, 0].detach().numpy()).max(),
                  np.abs(h2 - h1t[1, 0].detach().numpy()).max())
        max_err = max(max_err, err)
    print(f"int8-vs-fp32 max hidden error over 10 random steps: {max_err:.5f} "
          + ("OK" if max_err < 0.01 else "WARNING: check quantization"))

    # ---------------- demo table (device scenario) ----------------
    def stage_frac(gdd):
        if gdd < GDD_EM:
            return 0.0
        if gdd < GDD_SIL:
            return (gdd - GDD_EM) / (GDD_SIL - GDD_EM)
        if gdd < GDD_SIL + 0.25 * (GDD_MAT - GDD_SIL):
            return (gdd - GDD_SIL) / (0.25 * (GDD_MAT - GDD_SIL))
        if gdd < GDD_SIL + 0.75 * (GDD_MAT - GDD_SIL):
            return (gdd - GDD_SIL - 0.25 * (GDD_MAT - GDD_SIL)) / (0.5 * (GDD_MAT - GDD_SIL))
        return min(1.0, (gdd - GDD_SIL - 0.75 * (GDD_MAT - GDD_SIL)) / (0.25 * (GDD_MAT - GDD_SIL)))

    def next6(out, gdd, stg):
        return [out[0], out[1], gdd, stg, out[3], out[2]]  # swc, dep, gdd, stage, biomass, stress

    print("\nDemo: maize LOAM day 134 (hot, stressed, dry spell), 3-day planner, int8 vs fp32")
    print(f"{'irr':>5} | {'int8 d3 swc/stress':>20} | {'fp32 d3 swc/stress':>20} | {'water':>6} {'score':>8}")
    best_i = best_f = None
    for cand in ACTION_GRID:
        si, sf = list(STATE0), list(STATE0)
        gdd_i = gdd_f = STATE0[2]
        stg_i = stg_f = STATE0[3]
        outi = outf = None
        wi = wf = 0.0
        stress_i = stress_f = 0.0
        for k in range(HORIZON):
            irr = cand if k == 0 else 0.0
            wi += irr; wf += irr
            outi = model_step(si, FORECAST[k], irr, qs, bih, fc_w, fc_b, mean, std)
            outf = model_step(sf, FORECAST[k], irr, qs, bih, fc_w, fc_b, mean, std)
            stress_i += outi[2]; stress_f += outf[2]
            gdd_i += max(0.0, (FORECAST[k][0] + FORECAST[k][1]) / 2.0 - T_BASE)
            gdd_f = gdd_i
            stg_i = stg_f = stage_frac(gdd_i)
            si = next6(outi, gdd_i, stg_i)
            sf = next6(outf, gdd_f, stg_f)
        sc_i = -stress_i - WATER_COST * wi
        sc_f = -stress_f - WATER_COST * wf
        if best_i is None or sc_i > best_i[0]:
            best_i = (sc_i, cand)
        if best_f is None or sc_f > best_f[0]:
            best_f = (sc_f, cand)
        print(f"{cand:5.0f} | {outi[0]:8.4f} {outi[2]:8.3f} | {outf[0]:8.4f} {outf[2]:8.3f} | {wi:6.0f} {sc_i:8.3f}")
    print(f"recommendation (int8): irrigate {best_i[1]:.0f} mm today | (fp32): {best_f[1]:.0f} mm")

    # ---------------- write meta.py ----------------
    def fmt(xs, fmt_="%.8f"):
        return "(" + ", ".join(fmt_ % v for v in xs) + ")"
    meta = f'''# Auto-generated by export.py -- model constants for the ESP32-S3 world-model advisor
N_FEAT = {N_FEAT}
N_TGT = {N_TGT}
HIDDEN = {HIDDEN}
LAYERS = {LAYERS}
TGT_IDX = {tuple(TGT_IDX)}
OFF_WIH0 = {OFF_WIH0}
OFF_WHH0 = {OFF_WHH0}
OFF_WIH1 = {OFF_WIH1}
OFF_WHH1 = {OFF_WHH1}
OFF_FC = {OFF_FC}
OFF_SCALES = {OFF_SCALES}
OFF_BIASES = {OFF_BIASES}
FC_BIAS_OFFSET = {FC_BIAS_OFFSET}
BIAS_IH0 = {BIAS_IH0}
BIAS_HH0 = {BIAS_HH0}
BIAS_IH1 = {BIAS_IH1}
BIAS_HH1 = {BIAS_HH1}
NROWS_GRU = 384
FC_ROWS = 4
IN_0 = {ws[0].shape[1]}
IN_1 = {ws[2].shape[1]}

NORM_MEAN = {fmt(mean)}
NORM_STD = {fmt(std)}

FC = {FC}
WP = {WP}
TAW_MM = {TAW_MM}
T_BASE = {T_BASE}
GDD_EM = {GDD_EM}
GDD_SIL = {GDD_SIL}
GDD_MAT = {GDD_MAT}

STATE0 = {fmt(STATE0)}
ACTUAL_NEXT = {ACTUAL_NEXT}
FORECAST = {tuple((round(tmn,2), round(tmx,2), round(rn,2), round(eto,2)) for (tmn, tmx, rn, eto) in FORECAST)}
ACTION_GRID = {ACTION_GRID}
HORIZON = {HORIZON}
WATER_COST = {WATER_COST}
RAW_MM = {RAW_MM}
'''
    with open(os.path.join(args.device_dir, "meta.py"), "w") as f:
        f.write(meta)
    print(f"wrote meta.py ({os.path.getsize(os.path.join(args.device_dir, 'meta.py'))} bytes)")


if __name__ == "__main__":
    main()
