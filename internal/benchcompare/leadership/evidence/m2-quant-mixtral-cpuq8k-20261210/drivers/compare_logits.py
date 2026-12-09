"""Numerically compare all teacher-forced logits at the same causal prefixes."""

import array, hashlib, json, math, statistics, sys
from pathlib import Path

src, dst = map(Path, sys.argv[1:3])


def load(p):
    data = p.read_bytes()
    a = array.array("d" if p.suffix == ".f64" else "f")
    a.frombytes(data)
    if sys.byteorder != "little":
        a.byteswap()
    assert len(a) == 64 * 4096 and all(math.isfinite(x) for x in a)
    return a, hashlib.sha256(data).hexdigest()


aa, ah = load(src)
bb, bh = load(dst)
rows = []
for i in range(64):
    a = aa[i * 4096 : (i + 1) * 4096]
    b = bb[i * 4096 : (i + 1) * 4096]
    d = [v - u for u, v in zip(a, b)]
    amax = max(a)
    bmax = max(b)
    ea = [math.exp(v - amax) for v in a]
    eb = [math.exp(v - bmax) for v in b]
    sa = sum(ea)
    sb = sum(eb)
    logza = amax + math.log(sa)
    logzb = bmax + math.log(sb)
    aord = sorted(range(len(a)), key=a.__getitem__, reverse=True)
    bord = sorted(range(len(b)), key=b.__getitem__, reverse=True)
    kl = math.fsum(e / sa * (u - v) for e, u, v in zip(ea, a, b)) + logzb - logza
    rows.append(
        dict(
            input_token_id=(3 + i * 53) % 4096,
            position=i,
            top1=[aord[0], bord[0]],
            top5_intersection=len(set(aord[:5]) & set(bord[:5])),
            cpu_margin=a[aord[0]] - a[aord[1]],
            cpp_margin=b[bord[0]] - b[bord[1]],
            max_abs=max(map(abs, d)),
            rmse=math.sqrt(math.fsum(z * z for z in d) / 4096),
            rel_l2=math.sqrt(math.fsum(z * z for z in d) / math.fsum(z * z for z in a)),
            cosine=math.fsum(x * y for x, y in zip(a, b))
            / math.sqrt(math.fsum(x * x for x in a) * math.fsum(x * x for x in b)),
            kl_go_cpp=max(0.0, kl),
        )
    )
result = dict(
    reference_sha256=ah,
    candidate_sha256=bh,
    reference_file=src.name,
    candidate_file=dst.name,
    logits=len(aa),
    top1_agree=sum(r["top1"][0] == r["top1"][1] for r in rows),
    top5_overlap=sum(r["top5_intersection"] for r in rows) / (5 * 64),
    mean_kl=statistics.mean(r["kl_go_cpp"] for r in rows),
    max_kl=max(r["kl_go_cpp"] for r in rows),
    min_cosine=min(r["cosine"] for r in rows),
    max_abs=max(r["max_abs"] for r in rows),
    mean_rel_l2=statistics.mean(r["rel_l2"] for r in rows),
    max_rel_l2=max(r["rel_l2"] for r in rows),
    rows=rows,
)
print(json.dumps(result, indent=2))
