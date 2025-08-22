# File: MerCBO/experiments/test_functions/encoder_bo.py
# -*- coding: utf-8 -*-
import os
import sys
import json
import time
import pathlib
import subprocess
import tempfile

import torch
import numpy as np

THIS_FILE = pathlib.Path(__file__).resolve()
MERCBO_ROOT = THIS_FILE.parents[3]
TRANS_ROOT = pathlib.Path(os.environ.get("TRANSFORMER_ROOT", "/home/sveerepa/projects/transformer_bo")).resolve()

RESULTS_DIR = MERCBO_ROOT / "results" / "encoder_bo"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def _python_inline_runner() -> str:
    return (
        "import sys, json, pathlib; "
        "TRANS_ROOT=pathlib.Path(sys.argv[1]).resolve(); "
        "CFG_PATH=pathlib.Path(sys.argv[2]).resolve(); "
        "sys.path.insert(0, str(TRANS_ROOT)); "
        "from train import train_model; "
        "cfg=json.load(open(CFG_PATH,'r')); "
        "ppl=train_model(cfg); "
        "import json as _j; print(_j.dumps({'perplexity': float(ppl)}))"
    )

def is_connected(adjacency_matrix: np.ndarray) -> bool:
    from collections import deque
    A = (adjacency_matrix > 0).astype(np.uint8)
    num_nodes = A.shape[0]
    src, dst = 0, num_nodes - 1
    q = deque([src]); seen = {src}
    while q:
        u = q.popleft()
        for v in range(u + 1, num_nodes):
            if A[u, v] == 1 and v not in seen:
                seen.add(v); q.append(v)
    return dst in seen

class EncoderBO:
    """ BO over 21 binary skip bits + categorical (d_model, num_heads).
        Each eval trains the transformer using the SAME Python env as main.py.
    """
    def __init__(self, epochs: int = 10, warmup_points: int = 20, **kwargs):
        self.base_cfg = {
            "net_name": "model_dense_enc",
            "batch_size": 8,
            "num_epochs": int(epochs),
            "lr": 1e-4,
            "seq_len": 128,
            "d_models": [512],
            "num_layers": 6,
            "num_heads": 2,
            "datasource": "opus_books",
            "lang_src": "en",
            "lang_tgt": "it",
            "model_folder": "emb{d_model}_head{num_heads}_{lang_src}_{lang_tgt}_{net_name}",
            "model_basename": "tmodel_",
            "preload": None,
            "tokenizer_file": "tokenizer_{0}.json",
            "experiment_name": "runs/tmodel",
        }

        N = self.base_cfg["num_layers"]
        self.num_layers = N
        self.num_connections = (N + 1) * N // 2  # 21 for N=6
        self.d_model_options = [64, 128, 256, 512]
        self.head_options = [2, 4, 8, 16]

        # NumPy array preferred by MerCBO internals
        self.n_vertices = np.array(
            ([2] * self.num_connections) + [len(self.d_model_options)] + [len(self.head_options)],
            dtype=int,
        )

        self.adjacency_mat, self.fourier_freq, self.fourier_basis = self._build_graph_structures()
        self.suggested_init = self._generate_random_warmup_points(num_points=warmup_points)
        print(f"[EncoderBO] Warm-up: {self.suggested_init.shape[0]} valid architectures ready.")

    def _build_graph_structures(self):
        adj_mats, freqs, bases = [], [], []
        adj2 = torch.tensor([[0., 1.], [1., 0.]], dtype=torch.float32)
        freq2 = torch.ones(2, dtype=torch.float32)
        basis2 = torch.eye(2, dtype=torch.float32)
        for _ in range(self.num_connections):
            adj_mats.append(adj2.clone()); freqs.append(freq2.clone()); bases.append(basis2.clone())

        dm = len(self.d_model_options)
        adj_dm = torch.ones(dm, dm); adj_dm.fill_diagonal_(0)
        adj_mats.append(adj_dm); freqs.append(torch.arange(dm, dtype=torch.float32) + 1); bases.append(torch.eye(dm, dtype=torch.float32))

        hh = len(self.head_options)
        adj_h = torch.ones(hh, hh); adj_h.fill_diagonal_(0)
        adj_mats.append(adj_h); freqs.append(torch.arange(hh, dtype=torch.float32) + 1); bases.append(torch.eye(hh, dtype=torch.float32))
        return adj_mats, freqs, bases

    def _generate_random_warmup_points(self, num_points: int) -> torch.Tensor:
        print(f"[EncoderBO] Generating {num_points} random, valid warm-up points...")
        pts, seen = [], set()
        while len(pts) < num_points:
            conn_vec = np.random.randint(0, 2, size=self.num_connections)
            conn_mat = self._vector_to_matrix(conn_vec)
            if not is_connected(conn_mat):
                continue
            while True:
                i_dm = np.random.randint(0, len(self.d_model_options))
                i_hd = np.random.randint(0, len(self.head_options))
                if self.d_model_options[i_dm] % self.head_options[i_hd] == 0:
                    break
            full = np.concatenate([conn_vec, [i_dm, i_hd]])
            key = tuple(full.tolist())
            if key in seen: continue
            seen.add(key)
            pts.append(torch.tensor(full, dtype=torch.long))
        return torch.stack(pts)

    def _vector_to_matrix(self, vector: np.ndarray) -> np.ndarray:
        N = self.num_layers
        M = np.zeros((N + 1, N + 1), dtype=int)
        M[np.triu_indices(N + 1, k=1)] = vector
        return M

    def evaluate(self, x_vec: torch.Tensor) -> torch.Tensor:
        x_np = x_vec.cpu().numpy()
        conn_vec = x_np[:self.num_connections].astype(int)
        d_idx = int(x_np[self.num_connections]); h_idx = int(x_np[self.num_connections + 1])
        d_val = self.d_model_options[d_idx]; h_val = self.head_options[h_idx]

        conn_mat = self._vector_to_matrix(conn_vec)
        if (d_val % h_val) != 0 or (not is_connected(conn_mat)):
            return torch.tensor([-1e9], dtype=torch.float32)

        cfg = dict(self.base_cfg)
        cfg.update({
            "connections_matrix": conn_mat.tolist(),
            "d_models": [int(d_val)],
            "num_heads": int(h_val),
        })

        arch_hash = abs(hash(tuple(x_np.tolist())))
        cfg["model_folder"]    = f"nas_run_{arch_hash}"
        cfg["experiment_name"] = f"runs/nas/{arch_hash}"

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
            json.dump(cfg, tf); tf_path = tf.name

        try:
            # <- single-env: use the current interpreter
            cmd = [sys.executable, "-u", "-c", _python_inline_runner(), str(TRANS_ROOT), tf_path]
            env = os.environ.copy()
            # optional: pin to a specific GPU
            env.setdefault("CUDA_VISIBLE_DEVICES", "0")

            proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(TRANS_ROOT))
            if proc.returncode != 0:
                print("[EncoderBO] Subprocess failed:\nSTDOUT:\n", proc.stdout, "\nSTDERR:\n", proc.stderr)
                return torch.tensor([-1e9], dtype=torch.float32)

            last = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
            ppl = float(json.loads(last)["perplexity"])

        except Exception as e:
            print("[EncoderBO] Exception during training:", repr(e))
            return torch.tensor([-1e9], dtype=torch.float32)
        finally:
            try: os.remove(tf_path)
            except Exception: pass

        # Per-eval CSV
        csv_path = RESULTS_DIR / f"dmodel_{d_val}_head_{h_val}.csv"
        header_needed = not csv_path.exists()
        dense_bits = "".join(map(str, conn_vec.astype(int).tolist()))
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(csv_path, "a") as f:
            if header_needed:
                f.write("timestamp,d_model,num_heads,dense_21bit,perplexity,arch_id\n")
            f.write(f"{ts},{d_val},{h_val},{dense_bits},{ppl:.6f},{arch_hash}\n")

        return torch.tensor([-ppl], dtype=torch.float32)
