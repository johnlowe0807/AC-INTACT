"""Build a small evaluation file from a full dataset on Hugging Face, without downloading it.

    python tools/make_eval_file.py <out.h5> --task reacher [--seeds 0 1 42 2 3] [--episodes 100]

The file has the full file's layout. Every non-image column is copied whole, so the evaluation's scalers and episode
sampling see exactly what they see on the full file. Image chunks are copied only for the episodes that evaluate.py
draws for those seeds (eval/protocol.py's own sampling), as raw stored bytes, so they are identical to the full
file's. Chunks left out read as zeros. The chosen episodes are recorded in the `eval_subset_episodes` attribute.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import threading

import h5py
import hdf5plugin  # noqa: F401  (registers the Blosc filter the image chunks use)
import numpy as np
import requests
from huggingface_hub import HfFileSystem

FILES = dict(pusht="pusht_expert_train.h5", cube="cube_single_expert.h5", reacher="reacher.h5", tworoom="tworoom.h5")
REMOTE = URL = None   # set from --task in main()
_local = threading.local()


_cdn = {"url": None}
_cdn_lock = threading.Lock()


def cdn_url(refresh=False):
    """The CDN address the Hub redirects to (signed, expires): fetching from it directly avoids the Hub's rate limit."""
    with _cdn_lock:
        if refresh or _cdn["url"] is None:
            r = requests.head(URL, allow_redirects=False, timeout=60)
            _cdn["url"] = r.headers.get("Location") or URL
        return _cdn["url"]


def get_range(start, size):
    """Exactly bytes [start, start + size) of the remote file, by an HTTP range request (retried)."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    last = None
    for attempt in range(12):
        try:
            r = _local.session.get(cdn_url(), headers={"Range": f"bytes={start}-{start + size - 1}"}, timeout=60)
            if r.status_code == 206 and len(r.content) == size:
                return r.content
            last = f"HTTP {r.status_code}, {len(r.content)} bytes"
            if r.status_code in (401, 403):
                cdn_url(refresh=True)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 30)))
                continue
        except requests.RequestException as e:
            last = repr(e)
        time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"range {start}+{size} failed 12 times; last: {last}")


def chunk_infos(dset):
    infos = []
    if hasattr(dset.id, "chunk_iter"):
        dset.id.chunk_iter(infos.append)
    else:
        infos = [dset.id.get_chunk_info(i) for i in range(dset.id.get_num_chunks())]
    return infos


def copy_chunks(src, dst, infos, threads=16):
    def fetch(info):
        return info, get_range(info.byte_offset, info.size)
    done = 0
    with ThreadPoolExecutor(threads) as pool:
        for info, data in pool.map(fetch, infos):
            dst.id.write_direct_chunk(info.chunk_offset, data, info.filter_mask)
            done += 1
            if done % 2000 == 0:
                print(f"  {src.name}: {done}/{len(infos)} chunks", flush=True)


def is_vlen(dset):
    """Variable-length strings keep their bytes in the file's global heap, not in the chunks, so a raw chunk copy
    would carry dangling heap pointers (cube's privileged_target_task)."""
    return dset.dtype.kind == "O" or h5py.check_vlen_dtype(dset.dtype) is not None


def copy_by_value(src, out, name):
    if name in out:
        del out[name]
    dst = out.create_dataset(name, shape=src.shape, dtype=src.dtype, chunks=src.chunks)
    dst.attrs.update(dict(src.attrs))
    # each read chases heap pointers over HTTP (~1 s per 1000 rows), so read ranges in parallel on own handles
    step, path = 20_000, REMOTE

    def read(i):
        with h5py.File(HfFileSystem().open(path, "rb", block_size=1 << 20), "r") as f:
            return i, f[name][i:i + step]
    with ThreadPoolExecutor(16) as pool:
        for i, values in pool.map(read, range(0, src.shape[0], step)):
            dst[i:i + step] = values
    first = dst[:3]
    print(f"{name}: variable-length, copied by value ({src.shape[0]} rows), e.g. {first.tolist()}", flush=True)


def sampled_episodes(episode_idx, step_idx, seed, n, goal_offset=25):
    """eval/protocol.py's sampling without a manifest: n start rows from a fresh default_rng(seed)."""
    longest = np.zeros(episode_idx.max() + 1, dtype=np.int64)
    np.maximum.at(longest, episode_idx, step_idx)
    valid = np.nonzero(step_idx <= (longest + 1 - goal_offset - 1)[episode_idx])[0]
    rows = np.sort(valid[np.random.default_rng(seed).choice(len(valid) - 1, size=n, replace=False)])
    return set(int(e) for e in episode_idx[rows])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--task", choices=sorted(FILES), required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 42, 2, 3], help="evaluation seeds")
    p.add_argument("--episodes", type=int, default=100, help="episodes per seed")
    a = p.parse_args()
    global REMOTE, URL
    REMOTE = f"DavidSunok/SADL/datasets/{FILES[a.task]}"
    URL = f"https://huggingface.co/DavidSunok/SADL/resolve/main/datasets/{FILES[a.task]}"

    episodes = set()
    fs = HfFileSystem()
    remote = h5py.File(fs.open(REMOTE, "rb", block_size=1 << 20), "r")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".partial.h5")
    start = time.time()
    with h5py.File(tmp, "w") as out:
        out.attrs.update(dict(remote.attrs))
        for name, src in sorted(remote.items(), key=lambda kv: kv[0] == "pixels"):   # pixels last
            if is_vlen(src):
                copy_by_value(src, out, name)
                continue
            plist = src.id.get_create_plist()
            dst = h5py.Dataset(h5py.h5d.create(out.id, name.encode(), src.id.get_type(), src.id.get_space(), dcpl=plist))
            dst.attrs.update(dict(src.attrs))
            infos = chunk_infos(src)
            if name == "pixels":
                col = "episode_idx" if "episode_idx" in out else "ep_idx"
                for seed in a.seeds:
                    episodes |= sampled_episodes(out[col][:], out["step_idx"][:], seed, a.episodes)
                print(f"{len(episodes)} episodes for seeds {a.seeds} x {a.episodes}")
                offsets, lengths = remote["ep_offset"][:], remote["ep_len"][:]
                rows = src.chunks[0]
                wanted = set()
                for e in episodes:
                    wanted.update(range(int(offsets[e]) // rows, (int(offsets[e]) + int(lengths[e]) - 1) // rows + 1))
                infos = [i for i in infos if i.chunk_offset[0] // rows in wanted]
            print(f"{name}: {len(infos)} chunks, {sum(i.size for i in infos) / 1e6:.0f} MB", flush=True)
            copy_chunks(src, dst, infos)
        out.attrs["eval_subset_episodes"] = np.array(sorted(episodes), dtype=np.int64)
        out.attrs["eval_subset_source"] = f"hf://{REMOTE}"

    # spot check: decoded values equal the full file's
    with h5py.File(tmp, "r") as f:
        rng = np.random.default_rng(0)
        for name in [n for n in ("action", "state", "qpos", "step_idx", "episode_idx", "ep_idx") if n in f] + \
                [n for n in f if is_vlen(f[n])]:
            i = int(rng.integers(0, f[name].shape[0] - 1000))
            assert np.array_equal(f[name][i:i + 1000], remote[name][i:i + 1000], equal_nan=f[name].dtype.kind == "f"), name
        for e in rng.choice(sorted(episodes), 3, replace=False):
            o = int(remote["ep_offset"][e])
            assert np.array_equal(f["pixels"][o:o + 5], remote["pixels"][o:o + 5]), f"pixels of episode {e}"
    tmp.rename(a.out)
    print(f"{a.out}: {a.out.stat().st_size / 1e9:.2f} GB in {(time.time() - start) / 60:.1f} min; spot checks match")


if __name__ == "__main__":
    main()
