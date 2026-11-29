"""
Local evaluation of the pipeline on a private image set.

Produces, in an output directory that is never committed:
    report.html   self-contained review page (annotated images, per-runner tables, metrics,
                  an editor to record the expected bibs and export labels.csv)
    results.json  machine-readable results (no embeddings)
    images/       annotated copies of the input images

Ground truth is optional: <image_dir>/labels.csv with columns `filename,bibs`, where `bibs` is a
space/semicolon/pipe separated list (empty = the image has no taggable bibs). Images missing from
the file are reported as unlabelled and excluded from the metrics.
"""

import csv
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

LABELS_FILE = "labels.csv"
RETRO_SOURCES = ("face", "body", "fused")
SOURCE_ORDER = ("associated", "ocr", "face", "fused", "body")

COLORS = {
    "person": (46, 160, 67),
    "face": (56, 132, 255),
    "bib": (255, 140, 0),
    "bib_unused": (150, 150, 150),
    "link": (255, 214, 10),
}


# --------------------------------------------------------------------------- labels

def parse_bib_list(text):
    return sorted({b for b in re.split(r"[\s;|,]+", text or "") if b})


def load_labels(path):
    """Returns {filename: set(bibs)} or {} if the file does not exist."""
    path = Path(path)
    if not path.is_file():
        return {}
    labels = {}
    with path.open(newline="", encoding="utf-8") as f:
        rows = (r for r in csv.reader(f) if r and not r[0].lstrip().startswith("#"))
        for row in rows:
            name = row[0].strip()
            if name.lower() == "filename":
                continue
            labels[name] = set(parse_bib_list(" ".join(row[1:])))
    return labels


# --------------------------------------------------------------------------- metrics

def score_image(predicted, expected):
    """predicted: {bib: source}; expected: set or None (unlabelled)."""
    if expected is None:
        return {"labelled": False}
    pred = set(predicted)
    return {
        "labelled": True,
        "tp": sorted(pred & expected),
        "fp": sorted(pred - expected),
        "fn": sorted(expected - pred),
        "pass": pred == expected,
    }


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else None)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def aggregate(images):
    """Micro-averaged metrics plus per-source precision over labelled images."""
    labelled = [im for im in images if im["score"]["labelled"]]
    tp = sum(len(im["score"]["tp"]) for im in labelled)
    fp = sum(len(im["score"]["fp"]) for im in labelled)
    fn = sum(len(im["score"]["fn"]) for im in labelled)

    by_source = defaultdict(Counter)
    for im in labelled:
        correct = set(im["score"]["tp"])
        for bib, source in im["predicted"].items():
            by_source[source]["correct" if bib in correct else "wrong"] += 1
    for im in images:
        for source in im["predicted"].values():
            by_source[source]["total"] += 1

    sources = {}
    for source in sorted(by_source, key=lambda s: SOURCE_ORDER.index(s) if s in SOURCE_ORDER else 99):
        c = by_source[source]
        judged = c["correct"] + c["wrong"]
        sources[source] = {"total": c["total"], "correct": c["correct"], "wrong": c["wrong"],
                           "precision": c["correct"] / judged if judged else None}

    return {
        "images": len(images),
        "labelled_images": len(labelled),
        "passed_images": sum(1 for im in labelled if im["score"]["pass"]),
        "errors": sum(1 for im in images if im.get("error")),
        "overall": prf(tp, fp, fn),
        "by_source": sources,
    }


def compare_baseline(images):
    """Adds per-image 'baseline_diff' ({gained, lost}) and returns aggregate counts."""
    totals = Counter()
    for im in images:
        if "baseline_predicted" not in im:
            continue
        cur, base = set(im["predicted"]), set(im["baseline_predicted"])
        diff = {"gained": sorted(cur - base), "lost": sorted(base - cur)}
        im["baseline_diff"] = diff
        totals["gained"] += len(diff["gained"])
        totals["lost"] += len(diff["lost"])
        totals["changed_images"] += bool(diff["gained"] or diff["lost"])
        if im["score"]["labelled"]:
            expected = set(im["expected"])
            totals["gained_correct"] += len(set(diff["gained"]) & expected)
            totals["gained_wrong"] += len(set(diff["gained"]) - expected)
            totals["lost_correct"] += len(set(diff["lost"]) & expected)
    return dict(totals)


# --------------------------------------------------------------------------- result shaping

def _round(v, n=3):
    return None if v is None else round(float(v), n)


def runner_rows(result):
    rows = []
    for i, a in enumerate(result["associations"]):
        conf = a.get("confidence") or {}
        rows.append({
            "id": i + 1,
            "face_bbox": a["face"]["bbox"] if a.get("face") else None,
            "person_bbox": a["person"]["bbox"] if a.get("person") else None,
            "face_conf": _round(conf.get("face")),
            "person_conf": _round(conf.get("person")),
            "bib": a.get("bib_number"),
            "bib_bbox": a.get("bib_bbox"),
            "bib_ocr_conf": _round(conf.get("bib_ocr")),
            "association": conf.get("association_source"),
            "is_confident": bool(conf.get("is_confident")),
            "retroactive": bool(a.get("retroactive_match")),
            "match_source": a.get("match_source"),
            "match_score": _round(a.get("match_distance")),
            "match_round": a.get("match_round"),
        })
    return rows


def ocr_rows(result):
    rows = []
    for b in result.get("bib_boxes", []):
        rows.append({
            "text": b["original_number"],
            "refined": b["number"] if b["number"] != b["original_number"] else None,
            "confidence": _round(b.get("confidence")),
            "bbox": [int(v) for v in b["bbox"]],
        })
    return rows


def summarize_result(result, predicted, expected):
    return {
        "file": Path(result["image_path"]).name,
        "width": result["width"],
        "height": result["height"],
        "exif_orientation": result.get("exif_orientation", 1),
        "predicted": predicted,
        "expected": sorted(expected) if expected is not None else None,
        "score": score_image(predicted, expected),
        "runners": runner_rows(result),
        "ocr": ocr_rows(result),
        "counts": {
            "faces": len(result.get("faces", [])),
            "people": len(result.get("people", [])),
            "bibs": len(result.get("bib_boxes", [])),
        },
    }


# --------------------------------------------------------------------------- annotation

def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _box(draw, bbox, color, width):
    x, y, w, h = bbox
    draw.rectangle([x, y, x + w, y + h], outline=color, width=width)


def _tag(draw, xy, text, color, font):
    x, y = xy
    left, top, right, bottom = draw.textbbox((x, y), text, font=font)
    pad = max(2, (bottom - top) // 5)
    y = max(0, y - (bottom - top) - 2 * pad)
    left, top, right, bottom = draw.textbbox((x + pad, y + pad), text, font=font)
    draw.rectangle([left - pad, top - pad, right + pad, bottom + pad], fill=color)
    draw.text((x + pad, y + pad), text, fill=(0, 0, 0), font=font)


def annotate(image, summary, max_side=1600):
    """
    Draw people, faces, bibs, links and final labels; returns a resized RGB copy.

    Args:
        image: PIL Image or a path (reopened with a reduced-size JPEG decode)
    """
    if not isinstance(image, Image.Image):
        image = Image.open(image)
        image.draft("RGB", (max_side, max_side))  # decode JPEGs at reduced scale; no-op for others
    # Drawn on the image exactly as the pipeline saw it (EXIF rotation is not applied by the pipeline).
    img = image.convert("RGB")
    if max(img.size) > max_side:
        ratio = max_side / max(img.size)
        img = img.resize((int(img.width * ratio), int(img.height * ratio)), Image.LANCZOS)
    scale = img.width / summary["width"]  # detection coordinates are in original pixels

    def s(b):
        return [v * scale for v in b]

    draw = ImageDraw.Draw(img)
    lw = max(2, int(max(img.size) / 400))
    font = _font(max(12, int(max(img.size) / 60)))

    used = {tuple(int(v) for v in r["bib_bbox"]) for r in summary["runners"] if r["bib_bbox"]}
    for o in summary["ocr"]:
        color = COLORS["bib"] if tuple(o["bbox"]) in used else COLORS["bib_unused"]
        _box(draw, s(o["bbox"]), color, lw)
        label = o["refined"] or o["text"]
        _tag(draw, (o["bbox"][0] * scale, (o["bbox"][1] + o["bbox"][3]) * scale + 3 * lw + font.size),
             f"{label} {o['confidence']:.2f}" if o["confidence"] is not None else label, color, font)

    for r in summary["runners"]:
        anchor = None
        if r["person_bbox"]:
            _box(draw, s(r["person_bbox"]), COLORS["person"], lw)
            anchor = r["person_bbox"]
        if r["face_bbox"]:
            _box(draw, s(r["face_bbox"]), COLORS["face"], lw)
            anchor = anchor or r["face_bbox"]
        if r["bib_bbox"] and anchor:
            ax, ay, aw, ah = anchor
            bx, by, bw, bh = r["bib_bbox"]
            src = r["face_bbox"] or anchor
            fx, fy, fw, fh = src
            draw.line([((fx + fw / 2) * scale, (fy + fh / 2) * scale),
                       ((bx + bw / 2) * scale, (by + bh / 2) * scale)], fill=COLORS["link"], width=lw)
        if anchor:
            text = f"#{r['id']} "
            if r["bib"]:
                how = r["match_source"] if r["retroactive"] else r["association"]
                text += f"{r['bib']} ({how})"
            else:
                text += "no bib"
            color = COLORS["person"] if r["person_bbox"] else COLORS["face"]
            _tag(draw, (anchor[0] * scale, anchor[1] * scale), text, color, font)
    return img


# --------------------------------------------------------------------------- report

def _pct(v):
    return "–" if v is None else f"{v * 100:.1f}%"


def _chips(bibs, cls):
    return "".join(f'<span class="chip {cls}">{html.escape(b)}</span>' for b in bibs)


def _predicted_chips(im):
    score = im["score"]
    out = []
    for bib, source in sorted(im["predicted"].items()):
        verdict = ""
        if score["labelled"]:
            verdict = " ok" if bib in score["tp"] else " bad"
        mark = {" ok": "✓ ", " bad": "✗ "}.get(verdict, "")
        out.append(f'<span class="chip src-{source}{verdict}" title="source: {source}">'
                   f'{mark}{html.escape(bib)}<small>{source}</small></span>')
    return "".join(out) or '<span class="muted">none</span>'


def _runner_table(rows):
    if not rows:
        return '<p class="muted">No faces or people detected.</p>'
    head = ("<tr><th>#</th><th>Face</th><th>Person</th><th>Bib</th><th>OCR conf</th>"
            "<th>How</th><th>Match score</th></tr>")
    body = []
    for r in rows:
        how = (f"retro · {r['match_source']} · round {r.get('match_round') or 1}" if r["retroactive"]
               else (r["association"] or "—"))
        if r["bib"] and not r["retroactive"] and not r["is_confident"]:
            how += " (not confident)"
        body.append(
            f"<tr><td>{r['id']}</td><td>{r['face_conf'] if r['face_conf'] is not None else '—'}</td>"
            f"<td>{r['person_conf'] if r['person_conf'] is not None else '—'}</td>"
            f"<td>{html.escape(r['bib'] or '—')}</td>"
            f"<td>{r['bib_ocr_conf'] if r['bib_ocr_conf'] is not None and not r['retroactive'] else '—'}</td>"
            f"<td>{html.escape(how)}</td>"
            f"<td>{r['match_score'] if r['match_score'] is not None else '—'}</td></tr>")
    return f'<table class="grid">{head}{"".join(body)}</table>'


def _ocr_table(rows):
    if not rows:
        return '<p class="muted">No numeric OCR detections.</p>'
    body = "".join(
        f"<tr><td>{html.escape(o['text'])}</td><td>{html.escape(o['refined'] or '—')}</td>"
        f"<td>{o['confidence']}</td></tr>" for o in rows)
    return f'<table class="grid"><tr><th>OCR</th><th>Refined</th><th>Conf</th></tr>{body}</table>'


def _status(im):
    if im.get("error"):
        return "error", "Error"
    if not im["score"]["labelled"]:
        return "unlabelled", "Unlabelled"
    return ("pass", "Pass") if im["score"]["pass"] else ("fail", "Mismatch")


def _image_card(i, im):
    status, status_text = _status(im)
    tags = [status]
    rotated = ""
    if im.get("exif_orientation", 1) != 1:
        tags.append("rotated")
        rotated = ('<span class="badge fail" title="EXIF orientation tag is set; the pipeline processes '
                   'the un-rotated pixels shown here">EXIF rotated</span>')
    if any(s == "body" for s in im["predicted"].values()):
        tags.append("body")
    diff = im.get("baseline_diff")
    if diff and (diff["gained"] or diff["lost"]):
        tags.append("changed")

    score = im["score"]
    missing = ""
    if score.get("fn"):
        missing = f'<div class="row"><b>Missed</b>{_chips(score["fn"], "miss")}</div>'
    diff_html = ""
    if diff is not None:
        diff_html = (f'<div class="row"><b>vs --no-reid</b>'
                     f'{_chips(["+" + b for b in diff["gained"]], "gain")}'
                     f'{_chips(["−" + b for b in diff["lost"]], "lost")}'
                     f'{"" if diff["gained"] or diff["lost"] else "<span class=muted>no change</span>"}</div>')
    expected_val = " ".join(im["expected"]) if im["expected"] is not None else ""
    c = im["counts"]
    img_html = (f'<a href="images/{html.escape(im["annotated"])}" target="_blank">'
                f'<img loading="lazy" src="images/{html.escape(im["annotated"])}" alt=""></a>'
                if im.get("annotated") else f'<pre class="err">{html.escape(im.get("error", ""))}</pre>')

    return f"""
<article class="card" data-tags="{' '.join(tags)}" data-file="{html.escape(im['file'])}">
  <header><span class="badge {status}">{status_text}</span><h3>{html.escape(im['file'])}</h3>
    {rotated}
    <span class="muted">{c['faces']} faces · {c['people']} people · {c['bibs']} OCR bibs</span></header>
  <div class="body">
    <div class="media">{img_html}</div>
    <div class="details">
      <div class="row"><b>Tagged</b>{_predicted_chips(im)}</div>
      {missing}{diff_html}
      <label class="row expect"><b>Expected</b>
        <input type="text" data-file="{html.escape(im['file'])}" value="{html.escape(expected_val)}"
               placeholder="e.g. 1234 5678 (blank = none)" spellcheck="false">
        <span class="labelled-mark" title="Labelled in labels.csv or edited here"></span></label>
      <details><summary>Runners ({len(im['runners'])})</summary>{_runner_table(im['runners'])}</details>
      <details><summary>OCR detections ({len(im['ocr'])})</summary>{_ocr_table(im['ocr'])}</details>
    </div>
  </div>
</article>"""


CSS = """
:root{--bg:#f6f7f9;--card:#fff;--fg:#1d2129;--muted:#69707d;--line:#e2e5ea;--ok:#1f883d;--bad:#cf222e;
--warn:#bf8700;--accent:#3884ff;--chip:#eef1f5}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--card:#171a21;--fg:#e6e8eb;--muted:#9aa1ad;
--line:#2a2f39;--ok:#3fb950;--bad:#f85149;--warn:#d29922;--accent:#58a6ff;--chip:#222733}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1400px;margin:0 auto;padding:24px 16px 64px}h1{margin:0 0 4px;font-size:22px}
h2{font-size:16px;margin:28px 0 10px}.muted{color:var(--muted)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:16px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
.stat b{display:block;font-size:22px;font-variant-numeric:tabular-nums}.stat span{color:var(--muted);font-size:12px}
table.grid{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:6px 0}
.grid th,.grid td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left}
.grid th{color:var(--muted);font-weight:600;font-size:12px}
.toolbar{position:sticky;top:0;z-index:2;background:var(--bg);padding:10px 0;display:flex;flex-wrap:wrap;
gap:8px;align-items:center;border-bottom:1px solid var(--line)}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:8px;
padding:6px 12px;cursor:pointer}button.on{border-color:var(--accent);color:var(--accent)}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;margin:14px 0;overflow:hidden}
.card header{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;padding:10px 14px;
border-bottom:1px solid var(--line)}.card h3{margin:0;font-size:14px;word-break:break-all}
.card .body{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:14px;padding:14px}
@media (max-width:900px){.card .body{grid-template-columns:1fr}}
.media img{width:100%;height:auto;border-radius:8px;display:block}
.row{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:8px}.row>b{min-width:84px}
.chip{display:inline-flex;gap:5px;align-items:baseline;background:var(--chip);border-radius:999px;
padding:2px 10px;font-weight:600;font-variant-numeric:tabular-nums;border:1px solid transparent}
.chip small{font-weight:500;color:var(--muted);font-size:11px}
.chip.ok{border-color:var(--ok)}.chip.bad{border-color:var(--bad);color:var(--bad)}
.chip.miss{border:1px dashed var(--bad);color:var(--bad);background:transparent}
.chip.gain{border-color:var(--ok);color:var(--ok)}.chip.lost{border-color:var(--warn);color:var(--warn)}
.src-body small{color:var(--warn)}
.badge{font-size:11px;font-weight:700;text-transform:uppercase;padding:2px 8px;border-radius:6px;
background:var(--chip)}.badge.pass{color:var(--ok)}.badge.fail,.badge.error{color:var(--bad)}
.badge.unlabelled{color:var(--muted)}
.expect input{flex:1;min-width:140px;font:inherit;padding:5px 8px;border-radius:6px;
border:1px solid var(--line);background:var(--bg);color:var(--fg)}
.expect.edited input{border-color:var(--accent)}
details{margin-top:6px}summary{cursor:pointer;color:var(--muted)}
.legend span{display:inline-flex;align-items:center;gap:6px;margin-right:14px}
.legend i{width:14px;height:10px;border:3px solid;display:inline-block;border-radius:2px}
pre.err{white-space:pre-wrap;color:var(--bad)}
"""

JS = """
const RUN = document.body.dataset.run;
const KEY = 'bibeval-labels:' + RUN;
let drafts = {};
try { drafts = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) {}
const inputs = [...document.querySelectorAll('.expect input')];
for (const inp of inputs) {
  const f = inp.dataset.file;
  if (f in drafts) { inp.value = drafts[f]; inp.closest('.expect').classList.add('edited'); }
  inp.addEventListener('input', () => {
    drafts[f] = inp.value; inp.closest('.expect').classList.add('edited');
    try { localStorage.setItem(KEY, JSON.stringify(drafts)); } catch (e) {}
  });
}
function filter(tag, btn) {
  document.querySelectorAll('.toolbar [data-filter]').forEach(b => b.classList.toggle('on', b === btn));
  document.querySelectorAll('.card').forEach(c => {
    c.style.display = tag === 'all' || c.dataset.tags.split(' ').includes(tag) ? '' : 'none';
  });
}
document.querySelectorAll('.toolbar [data-filter]').forEach(b =>
  b.addEventListener('click', () => filter(b.dataset.filter, b)));
function csvCell(s) { return /[",\\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; }
document.getElementById('export').addEventListener('click', () => {
  const lines = ['filename,bibs'];
  for (const inp of inputs) {
    const labelled = inp.closest('.card').dataset.labelled === '1' || inp.dataset.file in drafts;
    if (!labelled) continue;
    const bibs = inp.value.split(/[\\s;|,]+/).filter(Boolean).join(' ');
    lines.push(csvCell(inp.dataset.file) + ',' + csvCell(bibs));
  }
  const blob = new Blob([lines.join('\\n') + '\\n'], {type: 'text/csv'});
  const a = Object.assign(document.createElement('a'), {href: URL.createObjectURL(blob), download: 'labels.csv'});
  a.click(); URL.revokeObjectURL(a.href);
});
document.getElementById('fill').addEventListener('click', () => {
  for (const inp of inputs) {
    const card = inp.closest('.card');
    if (inp.value.trim() || card.dataset.labelled === '1') continue;
    inp.value = card.dataset.predicted; inp.dispatchEvent(new Event('input'));
  }
});
"""


def _memory_html(memory):
    if not memory:
        return ""
    vram = memory.get("peak_vram_mb") is not None
    head = "<tr><th>Stage</th><th>Calls</th><th>Seconds</th><th>Peak RAM (MB)</th><th>+RAM</th>"
    if vram:
        head += "<th>Peak VRAM (MB)</th><th>+VRAM</th><th>torch alloc</th><th>torch reserved</th>"
    rows = []
    for name, st in memory["stages"].items():
        cells = [name, st["calls"], st["seconds"], st["peak_ram_mb"], st["max_ram_increase_mb"]]
        if vram:
            cells += [st["peak_vram_mb"], st["max_vram_increase_mb"],
                      st["torch_peak_allocated_mb"], st["torch_peak_reserved_mb"]]
        rows.append("<tr>" + "".join(f"<td>{html.escape(str('–' if c is None else c))}</td>" for c in cells)
                    + "</tr>")
    summary = f"Peak RAM {memory['peak_ram_mb']:.0f} MB"
    if vram:
        summary += f" · peak VRAM (device) {memory['peak_vram_mb']:.0f} MB"
    if memory.get("vram_budget"):
        summary += f" · budget {html.escape(memory['vram_budget'])}"
    if memory.get("counters"):
        summary += " · " + ", ".join(f"{html.escape(k)}={v}" for k, v in memory["counters"].items())
    return (f"<h2>Memory</h2><p class='muted'>{summary}</p>"
            f"<table class='grid'>{head}</tr>{''.join(rows)}</table>")


def _rounds_html(rounds):
    if not rounds:
        return ""
    rows = "".join(
        f"<tr><td>{r['round']}</td><td>{sum(r['matched'].values())}</td>"
        f"<td>{html.escape(', '.join(f'{k}: {v}' for k, v in sorted(r['matched'].items())) or '–')}</td>"
        f"<td>{r['promoted']}</td></tr>" for r in rounds)
    return ("<h2>Retroactive match rounds</h2><table class='grid'><tr><th>Round</th><th>Matches</th>"
            f"<th>By source</th><th>Promoted to gallery</th></tr>{rows}</table>")


def render_report(run, images, metrics, baseline=None):
    o = metrics["overall"]
    labelled = metrics["labelled_images"]

    stats = [
        (metrics["images"], "images"),
        (f"{labelled}", "labelled"),
        (f"{metrics['passed_images']}/{labelled}" if labelled else "–", "exact match"),
        (_pct(o["precision"]), "precision"),
        (_pct(o["recall"]), "recall"),
        (_pct(o["f1"]), "F1"),
    ]
    if metrics["errors"]:
        stats.append((metrics["errors"], "errors"))
    stat_html = "".join(f'<div class="stat"><b>{v}</b><span>{k}</span></div>' for v, k in stats)

    src_rows = "".join(
        f"<tr><td>{s}</td><td>{d['total']}</td><td>{d['correct']}</td><td>{d['wrong']}</td>"
        f"<td>{_pct(d['precision'])}</td></tr>" for s, d in metrics["by_source"].items())
    src_html = (f'<table class="grid"><tr><th>Source</th><th>Tagged</th><th>Correct</th><th>Wrong</th>'
                f'<th>Precision</th></tr>{src_rows}</table>' if src_rows
                else '<p class="muted">No bibs tagged.</p>')

    base_html = ""
    if baseline is not None:
        base_html = (
            "<h2>Compared with face-only (--no-reid)</h2><table class='grid'>"
            "<tr><th>Images changed</th><th>Bibs gained</th><th>…correct</th><th>…wrong</th>"
            "<th>Bibs lost</th><th>…that were correct</th></tr>"
            f"<tr><td>{baseline.get('changed_images', 0)}</td><td>{baseline.get('gained', 0)}</td>"
            f"<td>{baseline.get('gained_correct', 0) if labelled else '–'}</td>"
            f"<td>{baseline.get('gained_wrong', 0) if labelled else '–'}</td>"
            f"<td>{baseline.get('lost', 0)}</td>"
            f"<td>{baseline.get('lost_correct', 0) if labelled else '–'}</td></tr></table>")

    cfg = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>"
                  for k, v in run["config"].items())

    cards = []
    for i, im in enumerate(images):
        card = _image_card(i, im)
        predicted = html.escape(" ".join(sorted(im["predicted"])))
        card = card.replace('<article class="card"',
                            f'<article class="card" data-labelled="{1 if im["score"]["labelled"] else 0}" '
                            f'data-predicted="{predicted}"', 1)
        cards.append(card)

    filters = [("all", "All"), ("fail", "Mismatches"), ("unlabelled", "Unlabelled"),
               ("body", "Body matches"), ("error", "Errors")]
    if baseline is not None:
        filters.insert(3, ("changed", "Changed vs --no-reid"))
    filter_html = "".join(f'<button data-filter="{t}"{" class=on" if t == "all" else ""}>{n}</button>'
                          for t, n in filters)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bib Evaluation</title><style>{CSS}</style></head>
<body data-run="{html.escape(run['id'])}"><main>
<h1>Bib recognition evaluation</h1>
<div class="muted">{html.escape(run['started'])} · {html.escape(run['image_dir'])} ·
labels: {html.escape(run['labels'] or 'none')}</div>
<div class="cards">{stat_html}</div>
<div class="legend muted"><span><i style="border-color:rgb{COLORS['person']}"></i>person</span>
<span><i style="border-color:rgb{COLORS['face']}"></i>face</span>
<span><i style="border-color:rgb{COLORS['bib']}"></i>bib (assigned)</span>
<span><i style="border-color:rgb{COLORS['bib_unused']}"></i>bib (unassigned)</span>
<span><i style="border-color:rgb{COLORS['link']}"></i>runner → bib</span></div>
<h2>Precision by source</h2>{src_html}
<p class="muted">Sources: <b>associated</b> = OCR bib on a runner in this photo · <b>ocr</b> = unassigned
OCR text · <b>face</b>/<b>body</b>/<b>fused</b> = retroactive gallery match.</p>
{base_html}
{_rounds_html(run.get("match_rounds"))}
{_memory_html(run.get("memory"))}
<details><summary>Run configuration</summary><table class="grid">{cfg}</table></details>
<h2>Images</h2>
<div class="toolbar">{filter_html}<span style="flex:1"></span>
<button id="fill" title="Copy tagged bibs into empty Expected fields">Prefill expected from tagged</button>
<button id="export" class="primary">Download labels.csv</button></div>
<p class="muted">Edit <b>Expected</b> to record the correct bibs (saved in this browser), then download
labels.csv into the image folder and re-run to get metrics.</p>
{''.join(cards)}
</main><script>{JS}</script></body></html>"""


def _json_default(o):
    if hasattr(o, "item"):  # numpy scalar
        return o.item()
    if hasattr(o, "tolist"):  # numpy array
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def write_outputs(out_dir, run, images, metrics, baseline=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps({"run": run, "metrics": metrics, "baseline": baseline, "images": images}, indent=2,
                   default=_json_default),
        encoding="utf-8")
    report = out_dir / "report.html"
    report.write_text(render_report(run, images, metrics, baseline), encoding="utf-8")
    return report
