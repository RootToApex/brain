"""허가된 문서의 정확한 임베딩 입력을 읽기 전용으로 측정한다."""
import math
import os

from . import load_config
from .embed import clean_body, embed_text, text_hash
from .text import chunk_lines, headings, parse_frontmatter


def measure(chunks, cfg=None, store=None):
    cfg = cfg or load_config()
    limit = cfg.get("embed", {}).get("max_chars", 2000)
    if limit <= 0:
        raise ValueError("max_chars는 양수여야 함")
    lengths, losses, affected, hashes = [], [], set(), set()
    total_lost = body_lost = prefix_lost = estimated = 0
    for c in chunks:
        if c["path"].startswith("rec:"):
            continue
        prefix = c.get('embed_prefix', c["heading"] + "\n" + os.path.basename(c["path"]) + "\n")
        body = c['text'] if 'embed_prefix' in c else clean_body(c["text"])
        full = prefix + body
        lengths.append(len(full))
        hashes.add(text_hash(embed_text(c, cfg)))
        lost = max(0, len(full) - limit)
        total_lost += lost
        prefix_lost += max(0, len(prefix) - limit)
        body_lost += len(body) - min(len(body), max(0, limit - len(prefix)))
        if lost:
            affected.add(c["path"])
            losses.append(dict(path=c["path"], start=c["start"], end=c["end"],
                               lost_chars=lost, tail_hash=text_hash(full[limit:])))
        # E 구현 전의 문자 예산 기반 예비량이며 실제 분할 결과가 아니다.
        budget = max(1, limit - min(len(prefix), 256))
        overlap = min(100, budget // 4)
        estimated += 1 + math.ceil(max(0, len(body) - budget) / (budget - overlap)) if lost else 1
    model = cfg.get("embed", {}).get("model", "bge-m3")
    model_id = cfg.get("embed", {}).get("model_id", model)
    cached = set(store["hashes"]) if store and store.get("model") == model and store.get("model_id", model) == model_id else set()
    ordered = sorted(lengths)
    def percentile(p):
        return ordered[max(0, math.ceil(len(ordered) * p) - 1)] if ordered else 0
    files = {c["path"] for c in chunks if not c["path"].startswith("rec:")}
    return dict(chunks=len(lengths), truncated=len(losses), lost_chars=total_lost,
                prefix_lost_chars=prefix_lost, body_lost_chars=body_lost,
                truncation_rate=len(losses) / len(lengths) if lengths else 0,
                char_loss_rate=total_lost / sum(lengths) if sum(lengths) else 0,
                files=len(files), affected_files=len(affected),
                affected_file_rate=len(affected) / len(files) if files else 0,
                length_p50=percentile(.5), length_p95=percentile(.95), length_max=max(lengths, default=0),
                unique_hashes=len(hashes), unique_reused=len(hashes & cached), unique_new=len(hashes - cached),
                cache_available=store is not None,
                estimated_chunks=estimated, split_estimate_only=True, losses=losses)


def dry_run(cfg=None, paths=None, store=None, split_version=1):
    cfg = cfg or load_config()
    paths = paths if paths is not None else cfg.get("chunk_audit_paths")
    if not paths:
        raise ValueError("읽기 허가된 문서 경로를 --paths 또는 chunk_audit_paths로 명시해야 함")
    chunks = []
    for path in paths:
        if not str(path).endswith(".md"):
            raise ValueError("chunk-audit는 명시된 Markdown 문서만 읽음")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        lines = text.split("\n")
        fm, _ = parse_frontmatter(text)
        hs = headings(lines)
        title = fm.get("name") or next((h[2] for h in hs if h[1] == 1), "") or os.path.basename(path)
        for start, end, heading, body in chunk_lines(lines, cfg.get("chunk_max_lines", 80), title):
            chunks.append(dict(path=path, start=start, end=end, heading=heading, text=body))
    if split_version == 2:
        from .text import split_to_budget
        chunks = [p for c in chunks for p in split_to_budget(c, cfg)]
    result = measure(chunks, cfg, store)
    result['splitter_version'] = split_version
    if split_version == 2:
        result.update(estimated_chunks=len(chunks), split_estimate_only=False)
    return result
