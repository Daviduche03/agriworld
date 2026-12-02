# gru.py -- fixed-point int32 GRU for the AgriWorld world model (ESP32-S3 / MicroPython).
# int8 weights x int16 activations accumulate in int32 native (viper) code, so a full
# GRU step runs ~11x faster than pure-Python floats. Hidden state is kept as float32
# between steps (only quantized transiently for the matmul) to avoid drift over long
# rollouts. Output is the 4-dim normalized target prediction, like PyTorch model.step().
import math
import struct
from array import array

import micropython

from meta import (
    NROWS_GRU,
    FC_ROWS,
    HIDDEN,
    OFF_WHH0,
    OFF_WIH1,
    OFF_WHH1,
    OFF_FC,
    OFF_SCALES,
    OFF_BIASES,
    FC_BIAS_OFFSET,
    IN_0,
    IN_1,
)

KX = 2048
KX_INV = 1.0 / KX

_w = b""
_sih0 = _shh0 = _sih1 = _shh1 = array("f", [0.0] * NROWS_GRU)
_bih0 = _bhh0 = _bih1 = _bhh1 = array("f", [0.0] * NROWS_GRU)
_sfc = array("f", [0.0] * FC_ROWS)
_fcb = array("f", [0.0] * FC_ROWS)

_xi = array("h", [0] * 11)
_hq1 = array("h", [0] * HIDDEN)
_hq2 = array("h", [0] * HIDDEN)
_gx = array("i", [0] * (3 * HIDDEN))
_gh = array("i", [0] * (3 * HIDDEN))


@micropython.viper
def _mv(w: ptr8, off: int, x: ptr16, out: ptr32, rows: int, cols: int):
    for j in range(rows):
        acc = 0
        base = off + j * cols
        for i in range(cols):
            v = int(w[base + i])
            if v > 127:
                v -= 256
            xv = int(x[i])
            if xv > 32767:
                xv -= 65536
            acc += v * xv
        out[j] = acc


def _quant(v):
    q = int(v * KX)
    if q > 32767:
        q = 32767
    elif q < -32767:
        q = -32767
    return q


def _sigmoid(a):
    if a >= 0.0:
        e = math.exp(-a)
        return 1.0 / (1.0 + e)
    e = math.exp(a)
    return e / (1.0 + e)


def load(path="/weights/model.bin"):
    global _w, _sih0, _shh0, _sih1, _shh1, _sfc, _bih0, _bhh0, _bih1, _bhh1, _fcb
    with open(path, "rb") as f:
        raw = f.read()
    _w = raw[0 : OFF_FC + FC_ROWS * HIDDEN]
    sc = struct.unpack_from("<%df" % (4 * NROWS_GRU + FC_ROWS), raw, OFF_SCALES)
    bi = struct.unpack_from("<%df" % (4 * NROWS_GRU), raw, OFF_BIASES)
    _fcb = array("f", struct.unpack_from("<4f", raw, FC_BIAS_OFFSET))
    _sih0 = array("f", sc[0:NROWS_GRU])
    _shh0 = array("f", sc[NROWS_GRU : 2 * NROWS_GRU])
    _sih1 = array("f", sc[2 * NROWS_GRU : 3 * NROWS_GRU])
    _shh1 = array("f", sc[3 * NROWS_GRU : 4 * NROWS_GRU])
    _sfc = array("f", sc[4 * NROWS_GRU : 4 * NROWS_GRU + FC_ROWS])
    _bih0 = array("f", bi[0:NROWS_GRU])
    _bhh0 = array("f", bi[NROWS_GRU : 2 * NROWS_GRU])
    _bih1 = array("f", bi[2 * NROWS_GRU : 3 * NROWS_GRU])
    _bhh1 = array("f", bi[3 * NROWS_GRU : 4 * NROWS_GRU])
    return len(raw)


def step(xn, h1=None, h2=None):
    """One GRU timestep. xn: 11 normalized features. h1/h2: array('f') hidden or None.
    Hidden is updated in place and returned; pass it back to carry state across days.
    Returns (pred[4] normalized, h1, h2)."""
    if h1 is None:
        h1 = array("f", [0.0] * HIDDEN)
        h2 = array("f", [0.0] * HIDDEN)
    for i in range(11):
        _xi[i] = _quant(xn[i])
    # ---- layer 0 ----
    _mv(_w, 0, _xi, _gx, 384, IN_0)
    for j in range(HIDDEN):
        _hq1[j] = _quant(h1[j])
    _mv(_w, OFF_WHH0, _hq1, _gh, 384, HIDDEN)
    for j in range(HIDDEN):
        gxj = _sih0[j] * _gx[j] * KX_INV + _bih0[j]
        ghj = _shh0[j] * _gh[j] * KX_INV + _bhh0[j]
        r = _sigmoid(gxj + ghj)
        z = _sigmoid(
            _sih0[128 + j] * _gx[128 + j] * KX_INV + _bih0[128 + j]
            + _shh0[128 + j] * _gh[128 + j] * KX_INV + _bhh0[128 + j]
        )
        n = math.tanh(
            _sih0[256 + j] * _gx[256 + j] * KX_INV + _bih0[256 + j]
            + r * (_shh0[256 + j] * _gh[256 + j] * KX_INV + _bhh0[256 + j])
        )
        hv = (1.0 - z) * n + z * h1[j]
        h1[j] = hv
        _hq1[j] = _quant(hv)
    # ---- layer 1 ----
    _mv(_w, OFF_WIH1, _hq1, _gx, 384, IN_1)
    for j in range(HIDDEN):
        _hq2[j] = _quant(h2[j])
    _mv(_w, OFF_WHH1, _hq2, _gh, 384, HIDDEN)
    for j in range(HIDDEN):
        gxj = _sih1[j] * _gx[j] * KX_INV + _bih1[j]
        ghj = _shh1[j] * _gh[j] * KX_INV + _bhh1[j]
        r = _sigmoid(gxj + ghj)
        z = _sigmoid(
            _sih1[128 + j] * _gx[128 + j] * KX_INV + _bih1[128 + j]
            + _shh1[128 + j] * _gh[128 + j] * KX_INV + _bhh1[128 + j]
        )
        n = math.tanh(
            _sih1[256 + j] * _gx[256 + j] * KX_INV + _bih1[256 + j]
            + r * (_shh1[256 + j] * _gh[256 + j] * KX_INV + _bhh1[256 + j])
        )
        hv = (1.0 - z) * n + z * h2[j]
        h2[j] = hv
        _hq2[j] = _quant(hv)
    # ---- output head ----
    pred = [0.0] * FC_ROWS
    for j in range(FC_ROWS):
        off = OFF_FC + j * HIDDEN
        acc = 0
        for i in range(HIDDEN):
            v = _w[off + i]
            if v >= 128:
                v -= 256
            xv = _hq2[i]
            if xv > 32767:
                xv -= 65536
            acc += v * xv
        pred[j] = _sfc[j] * acc * KX_INV + _fcb[j]
    return pred, h1, h2
