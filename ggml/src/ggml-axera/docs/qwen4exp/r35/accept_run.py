#!/usr/bin/env python3
"""Run one real-GGUF MTP acceptance scenario on x86 llama-server."""
import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path('/data/junda/work/qsmall/q4a35')
SERVER = ROOT / 'llama_mtp/build-cpu/bin/llama-server'
MODEL = Path('/data2/qsmall/q4a35/hf_stage/Qwen4-35B-A3B-NVFP4.gguf')
OUT = ROOT / 'build/r35/accept'

PROMPTS = {
'zh': '''你要写一篇关于“中国城市化的过去、现在与未来”的长篇分析文章。请直接开始正文，从历史进程写起，依次讨论经济转型、社会结构、环境治理与未来挑战。要求每个部分都有具体论据和连贯段落，不要写提纲，不要使用小标题，不要重复。

中国的城市化进程''',
'en': '''Write a long-form essay on the history and future of urban cycling. Begin directly with the essay text, with flowing paragraphs covering the nineteenth-century bicycle, the automotive century, and contemporary bike infrastructure. Do not write an outline or headings. Do not repeat sentences.

The bicycle has always been more than a machine.''',
'code': '''# Implement a complete, production-quality Python module for a thread-safe LRU cache with TTL.
# Include a clear docstring, type hints, a class LRUCache with get, put, delete, clear,
# expiration handling, statistics, and a small __main__ self-test.
# Do not explain; output only code starting with the module docstring.
"""Thread-safe LRU cache with optional per-entry TTL."""
from __future__ import annotations

import threading
import time''',
'dialog': '''Alice: I've been thinking about leaving my job, but I'm not sure whether that is wise right now.
Bob: Don't decide yet. What is the part of the job that drains you most?
Alice: Mostly the lack of growth. The work is stable, but I have not learned a new technical area in two years.
Bob: Then separate temporary boredom from structural stagnation. If your responsibilities really have not changed in two years, it may be the latter.
Alice: I also worry that a new team could be worse, especially in a weak economy.
Bob: That is a fair concern. Let's make the decision concrete: what would a good offer need to include?
Alice: A different problem domain, a manager who coaches, and enough runway to learn without being punished for it.
Bob: Those are testable criteria. We can rank them, then look for evidence instead of relying on mood.
Alice: How should I start that process without alerting my current manager?
Bob:''',
'json': '''Generate JSON Lines: exactly one compact JSON object per line, no markdown, no commentary. Each object must have the keys "id", "title", "author", "year", "genre", and "summary". Continue the sequence with increasingly varied records; do not close the sequence and do not repeat records.

{"id": 1, "title": "The Salt Road", "author": "Mara Venn", "year": 1998, "genre": "historical", "summary": "A merchant's daughter crosses the desert and discovers a buried archive."}''',
}

def wait_port(port, proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f'server exited {proc.returncode}')
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=1):
                return
        except OSError:
            time.sleep(1)
    raise RuntimeError('timeout waiting for port')


def wait_ready(port, proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f'server exited {proc.returncode}')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError('timeout waiting for ready')

def post(port, path, obj, timeout=7200):
    data = json.dumps(obj).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def get(port, path, timeout=60):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}{path}', timeout=timeout) as r:
        return r.read().decode()

def metrics(port):
    txt = get(port, '/metrics')
    d = {'per_pos': {}}
    for line in txt.splitlines():
        if not line.startswith('llamacpp:'):
            continue
        name, val = line.split()[:2]
        if ':spec_decode_num_accepted_tokens_per_pos_total{' in name:
            pos = re.search(r'position="(\d+)"', name).group(1)
            d['per_pos'][int(pos)] = int(float(val))
        elif name == 'llamacpp:spec_decode_num_draft_tokens_total':
            d['draft'] = int(float(val))
        elif name == 'llamacpp:spec_decode_num_accepted_tokens_total':
            d['accepted'] = int(float(val))
        elif name == 'llamacpp:spec_decode_num_drafts_total':
            d['steps'] = int(float(val))
    return d

def diff(a, b):
    out = {'per_pos': {}, 'draft': b.get('draft',0)-a.get('draft',0),
           'accepted': b.get('accepted',0)-a.get('accepted',0),
           'steps': b.get('steps',0)-a.get('steps',0)}
    for k in sorted(set(a['per_pos']) | set(b['per_pos'])):
        out['per_pos'][k] = b['per_pos'].get(k,0)-a['per_pos'].get(k,0)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenario', choices=sorted(PROMPTS))
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--threads', type=int, default=24)
    ap.add_argument('--n-predict', type=int, default=512)
    ap.add_argument('--ctx', type=int, default=1024)
    ap.add_argument('--draft-max', type=int, default=3)
    args = ap.parse_args()
    sc = args.scenario
    log = OUT / f'{sc}.log'
    res_path = OUT / f'{sc}.json'
    env = dict(os.environ)
    env['LLAMA_SPEC_ADAPTIVE'] = '0'
    env['LLAMA_SPEC_PROF'] = '1'
    cmd = [str(SERVER), '-m', str(MODEL), '-c', str(args.ctx), '-b', '256',
           '-ub', '256', '-t', str(args.threads), '-np', '1', '--metrics',
           '--host', '127.0.0.1', '--port', str(args.port),
           '--spec-type', 'draft-mtp', '--spec-draft-n-max', str(args.draft_max),
           '--no-warmup', '--no-webui']
    with log.open('wb') as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    try:
        wait_port(args.port, proc)
        wait_ready(args.port, proc)
        print(f'[{sc}] server ready', flush=True)
        # Warm up graph build and MTP draft context with a tiny request.
        warm = post(args.port, '/completion', {
            'prompt': 'Hello', 'n_predict': 2, 'temperature': 0.0,
            'top_k': 1, 'top_p': 1.0, 'min_p': 0.0, 'repeat_penalty': 1.0,
            'ignore_eos': True, 'cache_prompt': False, 'stream': False,
        })
        print(f'[{sc}] warm done predicted={warm.get("tokens_predicted")}', flush=True)
        m0 = metrics(args.port)
        t0 = time.time()
        resp = post(args.port, '/completion', {
            'prompt': PROMPTS[sc], 'n_predict': args.n_predict,
            'temperature': 0.0, 'top_k': 1, 'top_p': 1.0, 'min_p': 0.0,
            'repeat_penalty': 1.0, 'ignore_eos': True, 'cache_prompt': False,
            'stream': False,
        })
        wall = time.time() - t0
        m1 = metrics(args.port)
        d = diff(m0, m1)
        content = resp.get('content', '')
        (OUT / f'{sc}.txt').write_text(content)
        t = resp.get('timings', {})
        result = {
            'scenario': sc, 'wall_s': wall, 'n_predict': args.n_predict,
            'tokens_predicted': resp.get('tokens_predicted'),
            'tokens_evaluated': resp.get('tokens_evaluated'),
            'timings': t, 'metrics_delta': d,
            'prompt_chars': len(PROMPTS[sc]), 'content_chars': len(content),
            'content_head': content[:300], 'content_tail': content[-300:],
        }
        if d['steps'] > 0:
            result['mean_accepted_drafts'] = d['accepted'] / d['steps']
            result['accept_per_pos'] = {
                str(k): v / d['steps'] for k, v in sorted(d['per_pos'].items())}
        result['cmd'] = cmd
        res_path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
        print(json.dumps({k: result[k] for k in result if k not in ('content_head','content_tail','cmd')},
                         indent=1, ensure_ascii=False), flush=True)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
