"""Inflate an XPU table with synthetic noise entries.

Optional utility for stress-testing retrieval against a large, partially-noisy
knowledge base. Reads whatever entries already live in the target table (see
`XPU_TABLE` / `dns` in `.env`) and synthesises additional entries via four
strategies:

  1. Context perturbation  (Python version, OS, tool-name noise)
  2. Cross-grafting        (context from A, signals from B, advice from C, atoms from one)
  3. Generalisation blur   (specific advice -> vague templates)
  4. Action perturbation   (signals and advice kept, atoms altered or dropped)

Synthesised rows are tagged with id prefixes `noise_ctx_*`, `noise_graft_*`,
`noise_vague_*`, `noise_action_*`, so they can be filtered or removed later
(e.g. `DELETE FROM xpu_entries WHERE id LIKE 'noise_%';`).

Usage:
    python scripts/inflate_xpu_db.py --target 2400

The script reads these env vars (all already defined in `.env.example`):
  dns          pgvector connection string
  XPU_TABLE    target table name (default: xpu_entries)
  EMBEDDING_*  embedding endpoint used for the synthesised text

The script writes:
  Up to (target - current_count) new rows into XPU_TABLE. Existing rows are
  not modified. Re-running is idempotent up to the target count.

This is a research utility — production runs do NOT need it.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env", override=True)

from src.xpu.xpu_adapter import XpuAtom, XpuEntry  # noqa: E402
from src.xpu.xpu_vector_store import XpuVectorStore, build_xpu_text, text_to_embedding  # noqa: E402


ZERO_TELEMETRY = {"hits": 0, "successes": 0, "failures": 0}
_OS_EXPANSIONS = ("macos", "windows")
_TOOL_NOISE = ("conda", "poetry", "pdm", "hatch", "uv", "mamba")


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _expand_labels(labels: list[str], choices: tuple[str, ...]) -> list[str]:
    available = [name for name in choices if name not in labels]
    if available:
        labels = [*labels, random.choice(available)]
    return list(dict.fromkeys(labels))


def _zero_telemetry() -> dict:
    return dict(ZERO_TELEMETRY)


def _entry_from_dict(raw: dict) -> XpuEntry:
    """Adapt a noise-row dict to the same object build_xpu_text embeds."""
    atoms = [
        XpuAtom(name=atom.get("name", ""), args=atom.get("args") or {})
        for atom in (raw.get("atoms") or [])
        if isinstance(atom, dict)
    ]
    advice = raw.get("advice_nl") or []
    if isinstance(advice, str):
        advice = [advice]
    return XpuEntry(
        id=str(raw.get("id") or ""),
        signals=raw.get("signals") or {},
        advice_nl=list(advice),
        atoms=atoms,
        telemetry=raw.get("telemetry") or _zero_telemetry(),
    )


def embedding_text(raw: dict) -> str:
    """Build the embedding input using the same fields as the clean import."""
    return build_xpu_text(_entry_from_dict(raw))


# ---------------------------------------------------------------------------
# Noise generators
# ---------------------------------------------------------------------------

def gen_context_perturbations(entry: dict, n: int = 2) -> list[dict]:
    """Rewrite the Python version and extend OS and tool labels when possible."""
    variants = []
    py_versions = ["3.8", "3.9", "3.10", "3.11", "3.12", "3.13"]

    for _ in range(n):
        v = copy.deepcopy(entry)
        signals = v.setdefault("signals", {})
        ctx = signals.setdefault("applicability", {})
        if isinstance(ctx, dict):
            ctx["python"] = [random.choice(py_versions)]
            ctx["os"] = _expand_labels(_as_list(ctx.get("os")) or ["linux"], _OS_EXPANSIONS)
            ctx["tools"] = _expand_labels(_as_list(ctx.get("tools")), _TOOL_NOISE)
        v["id"] = f"noise_ctx_{int(time.time())}_{os.urandom(3).hex()}"
        v["telemetry"] = _zero_telemetry()
        variants.append(v)
    return variants


def gen_cross_graft(entries: list[dict], n: int = 100) -> list[dict]:
    """Strategy 2: chimera entries — signals from B (with A's applicability), advice from C, a random subset of atoms from {A,B,C}."""
    variants = []
    for _ in range(n):
        a, b, c = random.sample(entries, 3)
        atoms = random.choice([a, b, c])["atoms"]
        signals_b = copy.deepcopy(b["signals"]) or {}
        a_app = (a.get("signals") or {}).get("applicability", {})
        signals_b["applicability"] = copy.deepcopy(a_app)
        v = {
            "id": f"noise_graft_{int(time.time())}_{os.urandom(3).hex()}",
            "signals": signals_b,
            "advice_nl": copy.deepcopy(c["advice_nl"]),
            "atoms": copy.deepcopy(random.sample(atoms, random.randint(min(1, len(atoms)), len(atoms)))),
            "telemetry": _zero_telemetry(),
        }
        variants.append(v)
        time.sleep(0.001)  # avoid id collisions
    return variants


def gen_vague_entries(entries: list[dict], n: int = 100) -> list[dict]:
    """Strategy 3: replace specific advice with generic templates."""
    vague_advice = [
        ["Check that the Python version satisfies the project's requirements",
         "Ensure the run uses a compatible Python version"],
        ["Install the project's dependencies",
         "Use pip install to fetch any missing dependencies"],
        ["Check whether the system has the required build tools",
         "Install build-essential or an equivalent toolchain"],
        ["Ensure the virtual environment is activated",
         "Create and activate a venv or conda environment"],
        ["Check that PATH includes the necessary directories",
         "Confirm the executables are reachable via PATH"],
        ["Run pip install -e . to install the project",
         "Install the project in editable mode before testing"],
        ["Install the test dependencies",
         "Check requirements-test.txt or pyproject.toml for test extras"],
        ["Check the configuration files",
         "Confirm env vars and configs match the test environment"],
        ["Upgrade pip and setuptools",
         "Run pip install --upgrade pip setuptools wheel"],
        ["Check network connectivity",
         "Confirm pip can reach PyPI"],
        ["Resolve dependency version conflicts",
         "Try pip install --force-reinstall to break ties"],
        ["Install system-level dependencies",
         "Use apt-get to fetch missing system libraries"],
    ]
    vague_signals_kw = [
        ["install failure", "dependency issue", "environment problem"],
        ["ModuleNotFoundError", "import error"],
        ["pip install", "package management"],
        ["build error", "compilation failure", "gcc"],
        ["Permission denied", "permission issue"],
        ["version conflict", "incompatible", "requires"],
    ]

    variants = []
    for _ in range(n):
        base = random.choice(entries)
        v = copy.deepcopy(base)
        v["id"] = f"noise_vague_{int(time.time())}_{os.urandom(3).hex()}"
        v["advice_nl"] = random.choice(vague_advice)
        v["signals"]["keywords"] = random.choice(vague_signals_kw)
        v["atoms"] = []  # vague advice carries no concrete action
        v["telemetry"] = _zero_telemetry()
        variants.append(v)
        time.sleep(0.001)
    return variants


def gen_action_perturbations(entries: list[dict], n: int = 100) -> list[dict]:
    """Strategy 4: keep signals and advice; make the atoms incorrect or incomplete."""
    seeds = [e for e in entries if e.get("atoms")]
    if not seeds:
        return []
    all_atoms = [a for e in seeds for a in e["atoms"]]

    variants = []
    for _ in range(n):
        v = copy.deepcopy(random.choice(seeds))
        atoms = v["atoms"]
        i = random.randrange(len(atoms))
        others = [a for a in all_atoms if a != atoms[i]]
        donors = [a for a in others if a["name"] == atoms[i]["name"]] or others
        if not donors or (len(atoms) > 1 and random.random() < 0.5):
            atoms.pop(i)
        else:
            atoms[i] = copy.deepcopy(random.choice(donors))
        v["id"] = f"noise_action_{int(time.time())}_{os.urandom(3).hex()}"
        v["telemetry"] = _zero_telemetry()
        variants.append(v)
        time.sleep(0.001)
    return variants


# ---------------------------------------------------------------------------
# DB helpers (use the same connection pool as the rest of the codebase)
# ---------------------------------------------------------------------------

def load_originals(store: XpuVectorStore) -> list[dict]:
    """Pull existing non-noise rows so they can be used as seed material."""
    table = store._table
    conn = store._get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT id, signals, advice_nl, atoms, telemetry "
                f"FROM {table} WHERE id NOT LIKE 'noise_%'"
            )
            rows = cur.fetchall()
    finally:
        store._put_conn(conn)

    entries = []
    for r in rows:
        entries.append({
            "id": r[0],
            "signals": r[1],
            "advice_nl": r[2],
            "atoms": r[3],
            "telemetry": r[4],
        })
    return entries


def current_count(store: XpuVectorStore) -> int:
    table = store._table
    conn = store._get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {table}")
            n = cur.fetchone()[0]
    finally:
        store._put_conn(conn)
    return n


def compute_and_insert(store: XpuVectorStore, variants: list[dict], batch_label: str) -> int:
    """Embed each variant and upsert it into the target table."""
    table = store._table
    conn = store._get_conn()
    inserted = 0
    try:
        with conn.cursor() as cur:
            for i, v in enumerate(variants):
                embed_text = embedding_text(v)

                try:
                    embedding = text_to_embedding(embed_text)
                except Exception as e:
                    print(f"  [{batch_label}] embedding failed ({i + 1}): {e}", file=sys.stderr)
                    continue

                embedding_str = "[" + ",".join(str(float(x)) for x in embedding) + "]"

                try:
                    cur.execute(
                        f"""
                        INSERT INTO {table}
                            (id, signals, advice_nl, atoms, embedding, telemetry)
                        VALUES (%s, %s, %s, %s, %s::vector, %s)
                        ON CONFLICT (id) DO NOTHING
                        """,
                        (
                            v["id"],
                            json.dumps(v["signals"], ensure_ascii=False),
                            json.dumps(v["advice_nl"], ensure_ascii=False),
                            json.dumps(v["atoms"], ensure_ascii=False),
                            embedding_str,
                            json.dumps(v["telemetry"], ensure_ascii=False),
                        ),
                    )
                    inserted += 1
                except Exception as e:
                    print(f"  [{batch_label}] insert failed ({i + 1}): {e}", file=sys.stderr)
                    conn.rollback()
                    continue

                if (i + 1) % 50 == 0:
                    conn.commit()
                    print(f"  [{batch_label}] progress: {i + 1}/{len(variants)}")

            conn.commit()
    finally:
        store._put_conn(conn)
    return inserted


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Inflate an XPU table with synthetic noise entries.")
    parser.add_argument("--target", type=int, default=2400, help="target total row count (default: 2400)")
    args = parser.parse_args()

    store = XpuVectorStore()
    try:
        print(f"target: {args.target}")
        cur_count = current_count(store)
        print(f"current: {cur_count}")

        originals = load_originals(store)
        print(f"seed originals: {len(originals)}")
        if not originals:
            print("table holds no non-noise rows; cannot synthesise from empty seed.", file=sys.stderr)
            return 1

        need = args.target - cur_count
        if need <= 0:
            print("target already reached; nothing to do.")
            return 0

        # Mixture: 1/3 context perturbation, 1/4 cross-graft, 1/4 vague, 1/6 action perturbation.
        n_ctx = need // 3
        n_graft = need // 4
        n_vague = need // 4
        n_action = need - n_ctx - n_graft - n_vague

        print(
            f"\nplan: context-perturb {n_ctx} + cross-graft {n_graft} + "
            f"vague {n_vague} + action-perturb {n_action} = {need}"
        )

        # 1. Context perturbation
        print(f"\n[1/4] context perturbation ({n_ctx})...")
        ctx_variants = []
        per_entry = max(1, n_ctx // len(originals))
        sampled = random.sample(originals, min(len(originals), n_ctx // max(per_entry, 1)))
        for e in sampled:
            ctx_variants.extend(gen_context_perturbations(e, per_entry))
        ctx_variants = ctx_variants[:n_ctx]
        inserted = compute_and_insert(store, ctx_variants, "ctx")
        print(f"  inserted {inserted}, table now {current_count(store)}")

        # 2. Cross-graft
        print(f"\n[2/4] cross-graft ({n_graft})...")
        graft_variants = gen_cross_graft(originals, n_graft)
        inserted = compute_and_insert(store, graft_variants, "graft")
        print(f"  inserted {inserted}, table now {current_count(store)}")

        # 3. Generalisation blur
        print(f"\n[3/4] generalisation blur ({n_vague})...")
        vague_variants = gen_vague_entries(originals, n_vague)
        inserted = compute_and_insert(store, vague_variants, "vague")
        print(f"  inserted {inserted}, table now {current_count(store)}")

        # 4. Action perturbation
        print(f"\n[4/4] action perturbation ({n_action})...")
        action_variants = gen_action_perturbations(originals, n_action)
        inserted = compute_and_insert(store, action_variants, "action")
        print(f"  inserted {inserted}, table now {current_count(store)}")

        print(f"\ndone. final size: {current_count(store)}")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
