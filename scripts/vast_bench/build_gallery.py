"""Phase 5: Build comprehensive SUMMARY.md + randomized blind listening HTML gallery."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import shutil
from pathlib import Path
from typing import Any

from .common import hf_push_file, hf_push_folder, setup_logging

logger = logging.getLogger("vast_bench.gallery")


def _fmt(v: Any, digits: int = 3, pct: bool = False) -> str:
    if v is None or not isinstance(v, (int, float)) or v != v:
        return "—"
    return f"{v * 100:.1f}%" if pct else f"{v:.{digits}f}"


def build_summary_and_gallery(
    data_dir: Path,
    out_dir: Path,
    *,
    hf_repo: str | None = None,
    hf_prefix: str = "vast_bench_v1",
) -> tuple[Path, Path]:
    lines: list[str] = [
        "# voicepaw2 Exhaustive Vast.ai Benchmark Report",
        "",
    ]

    # --- Phase 0 ---
    p0_file = out_dir / "phase0_data" / "phase0.done.json"
    if p0_file.exists():
        p0 = json.loads(p0_file.read_text(encoding="utf-8"))
        lines += [
            "## Phase 0: Dataset & 4-Judge Ground-Truth Ceiling",
            f"- Clips: **{p0.get('n_train', 0)} train**, **{p0.get('n_val', 0)} val**, **{p0.get('n_unseen_val', 0)} strictly unseen deep males**",
        ]
        ceil = p0.get("gt_female_ceiling")
        if ceil:
            lines.append(
                f"- GT Female Ceiling: `sim_tgt={_fmt(ceil.get('sim_tgt'))}`, "
                f"`UTMOS22={_fmt(ceil.get('utmos22'), 2)}`, `DNSMOS={_fmt(ceil.get('dnsmos_ovr'), 2)}` "
                f"(bak=`{_fmt(ceil.get('dnsmos_bak'), 2)}`), `CER={_fmt(ceil.get('cer'), pct=True)}`, "
                f"`GT Unseen Male CER={_fmt(p0.get('gt_unseen_male_cer'), pct=True)}`"
            )
        lines.append("")

    # --- Phase 1: F0 ---
    p1_file = out_dir / "phase1_f0" / "phase1_f0.done.json"
    if p1_file.exists():
        p1 = json.loads(p1_file.read_text(encoding="utf-8"))
        lines += [
            "## Phase 1: Exhaustive F0 Extractor Benchmark",
            "",
            "| Method | Syn Clean | Syn Fry | Syn 12dB | Real M Cons | Real M OctErr | Real F Cons | Real M 20dB | Chunk200 | ms/200ms | RTF |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m, r in p1.items():
            if "error" in r:
                lines.append(f"| `{m}` | ERROR: {r['error'][:40]} | | | | | | | | | |")
                continue
            lines.append(
                f"| `{m}` | {_fmt(r.get('synth_clean_rpa'), pct=True)} | {_fmt(r.get('synth_fry_rpa'), pct=True)} | "
                f"{_fmt(r.get('synth_12db_rpa'), pct=True)} | {_fmt(r.get('real_M_cons_rpa'), pct=True)} | "
                f"{_fmt(r.get('real_M_cons_oct'), pct=True)} | {_fmt(r.get('real_F_cons_rpa'), pct=True)} | "
                f"{_fmt(r.get('real_M_20db_rpa'), pct=True)} | {_fmt(r.get('chunk200_rpa'), pct=True)} | "
                f"{_fmt(r.get('chunk200_ms'), 1)} | {_fmt(r.get('rtf'), 4)} |"
            )
        lines.append("")

    # --- Phase 2: Content Encoders ---
    p2_file = out_dir / "phase2_encoders" / "phase2_encoders.done.json"
    if p2_file.exists():
        p2 = json.loads(p2_file.read_text(encoding="utf-8"))
        lines += [
            "## Phase 2: Stage-1 Content Encoder Battery (6 Orthogonal Axes + Pre-Lift)",
            "",
            "| Encoder | Lic | Hz | Dim | VTLP Cos | Gender LOSO | PreLift LOSO | Phoneme | Para F1 | Noisy20 | Chk200 | GPU ms/200 | CPU ms/200 | Stage1 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in p2:
            lines.append(
                f"| `{r['name']}` | {r.get('license','')} | {r.get('native_hz','')} | {r.get('dim','')} | "
                f"{_fmt(r.get('vtlp_cos_norm'))} | {_fmt(r.get('mlp_gender_loso_norm'), pct=True)} | "
                f"{_fmt(r.get('prelift_gender_loso_norm'), pct=True)} | {_fmt(r.get('phoneme_acc'), pct=True)} | "
                f"{_fmt(r.get('paraling_f1'), pct=True)} | {_fmt(r.get('noisy20_cos_norm'))} | "
                f"{_fmt(r.get('chunk200_cos'))} | {_fmt(r.get('gpu_ms_200'), 1)} | {_fmt(r.get('cpu_ms_200'), 1)} | "
                f"**{_fmt(r.get('stage1_score'), 1)}** |"
            )
        lines.append("")

    # --- Phase Vocoder Extraction Assessment ---
    pv_file = out_dir / "phase_vocoder" / "vocoder_extract.done.json"
    if pv_file.exists():
        pv = json.loads(pv_file.read_text(encoding="utf-8"))
        lines += [
            "## Vocoder Initial Quality Assessment (so-vits-svc-fork G_0 & RVC v2 f0G48k vs BigVGAN-v2 24k)",
            "",
            "| Vocoder | Dec Params | Sim Self | JA CER ↓ | UTMOS22 | DNSMOS (Bak) | F0 Corr | Flatness | GPU RTF |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for vname, vs in pv.get("summary", {}).items():
            if "error" in vs:
                lines.append(f"| `{vname}` | ERROR: {vs['error'][:40]} | | | | | | | |")
                continue
            lines.append(
                f"| `{vname}` | {_fmt(vs.get('dec_params_m'), 1)}M | {_fmt(vs.get('sim_self'))} | "
                f"{_fmt(vs.get('cer'), pct=True)} | {_fmt(vs.get('utmos22'), 2)} | "
                f"{_fmt(vs.get('dnsmos_ovr'), 2)} ({_fmt(vs.get('dnsmos_bak'), 2)}) | "
                f"{_fmt(vs.get('f0_corr'), 2)} | {_fmt(vs.get('flatness_2_10k'), 3)} | {_fmt(vs.get('rtf_gpu'), 4)} |"
            )
        lines.append("")

    # --- Phase 3 & 4: Downstream Mini-VC ---
    gallery_dir = out_dir / "gallery"
    gallery_audio = gallery_dir / "audio"
    gallery_audio.mkdir(parents=True, exist_ok=True)
    blind_items: list[dict[str, Any]] = []
    copied_sources: dict[str, str] = {}

    if pv_file.exists():
        pv = json.loads(pv_file.read_text(encoding="utf-8"))
        for vname, recs in pv.get("samples", {}).items():
            picked = [r for r in recs if r["idx"] in (0, 3, 6, 9, 12)] or recs[:5]
            for r in picked:
                wp = Path(r["wav"])
                if not wp.exists():
                    continue
                tok = hashlib.sha256(f"voc|{vname}|{r['idx']}|vp2".encode()).hexdigest()[:10]
                dst = f"clip_{tok}.wav"
                shutil.copy2(wp, gallery_audio / dst)
                blind_items.append({
                    "id": tok,
                    "group": f"phase_vocoder: {r['speaker']} (#{r['idx']:02d})",
                    "phase": "phase_vocoder",
                    "src_speaker": r["speaker"],
                    "tgt_speaker": r["speaker"],
                    "gt_text": r.get("gt_text", ""),
                    "src_audio": "",
                    "audio": f"audio/{dst}",
                    "label": f"vocoder:{vname}",
                    "description": f"Vocoder reconstruction ({vname})",
                    "metrics": r.get("metrics", {}),
                })

    for phase_key, title in (
        ("phase3", "Phase 3: Controlled Downstream Mini-VC Content Encoder Shootout"),
        ("phase4", "Phase 4: Objective, Dynamic-Chunk Streaming, Anti-Manliness & 65M Swappability Ablations"),
    ):
        p_dir = out_dir / phase_key
        if not p_dir.exists():
            continue
        trials = sorted(p_dir.glob("*/result.done.json"))
        if not trials:
            continue
        lines += [
            f"## {title}",
            "",
            "| Trial | Mode | Enc | Params | VC Score | Anti-Male Margin | Sim Tgt | Sim Src | JA CER ↓ | UTMOS22 | DNSMOS (Bak) | F0 Corr | Flatness |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for tf in trials:
            data = json.loads(tf.read_text(encoding="utf-8"))
            spec = data["spec"]
            n_m = data["n_params"] / 1e6
            for mode_tag, ms in data.get("modes", {}).items():
                if ms.get("dry_run"):
                    continue
                lines.append(
                    f"| `{spec['name']}` | `{mode_tag}` | `{spec['encoder']}` | {n_m:.1f}M | "
                    f"**{_fmt(ms.get('vc_score'), 1)}** | {_fmt(ms.get('anti_male_margin'))} | "
                    f"{_fmt(ms.get('sim_tgt'))} | {_fmt(ms.get('sim_src'))} | "
                    f"{_fmt(ms.get('cer'), pct=True)} | {_fmt(ms.get('utmos22'), 2)} | "
                    f"{_fmt(ms.get('dnsmos_ovr'), 2)} ({_fmt(ms.get('dnsmos_bak'), 2)}) | "
                    f"{_fmt(ms.get('f0_corr'), 2)} | {_fmt(ms.get('flatness_2_10k'), 3)} |"
                )
            # Collect 4 representative blind-test clips per trial+mode (1 per unseen deep male!)
            for mode_tag, recs in data.get("samples", {}).items():
                picked = [r for r in recs if r["pair_idx"] in (0, 5, 10, 15)] or recs[:4]
                for r in picked:
                    src_p = Path(r["src_path"])
                    conv_p = Path(r["conv_wav"])
                    if not conv_p.exists():
                        continue
                    # Copy source male reference once
                    src_key = f"src_{r['pair_idx']:02d}_{r['src_speaker']}.wav"
                    if src_key not in copied_sources and src_p.exists():
                        shutil.copy2(src_p, gallery_audio / src_key)
                        copied_sources[src_key] = f"audio/{src_key}"

                    # Blind opaque filename so user cannot guess by inspecting URL!
                    token = hashlib.sha256(f"{spec['name']}|{mode_tag}|{r['pair_idx']}|vp2".encode()).hexdigest()[:10]
                    dst_name = f"clip_{token}.wav"
                    shutil.copy2(conv_p, gallery_audio / dst_name)
                    blind_items.append({
                        "id": token,
                        "group": f"{phase_key}:{r['src_speaker']} -> {r['tgt_speaker']} (#{r['pair_idx']:02d})",
                        "phase": phase_key,
                        "src_speaker": r["src_speaker"],
                        "tgt_speaker": r["tgt_speaker"],
                        "gt_text": r.get("gt_text", ""),
                        "src_audio": copied_sources.get(src_key, ""),
                        "audio": f"audio/{dst_name}",
                        "label": f"{spec['name']} [{mode_tag}]",
                        "description": spec.get("description", ""),
                        "metrics": r.get("metrics", {}),
                    })
        lines.append("")

    summary_path = out_dir / "SUMMARY.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    # Randomize blind items deterministically within each group
    rng = random.Random(2026)
    rng.shuffle(blind_items)
    # Build standalone interactive HTML blind listening test!
    data_json = json.dumps(blind_items, ensure_ascii=False)
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>voicepaw2 Blind Listening Test</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 1100px; margin: 24px auto; padding: 0 16px; background: #11141a; color: #e8ecf1; }}
  h1, h2 {{ color: #fff; }}
  .controls {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 16px 0; position: sticky; top: 0; background: #11141a; padding: 12px 0; border-bottom: 1px solid #2b3240; z-index: 10; }}
  button {{ background: #2b6cb0; color: #fff; border: 0; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }}
  button.secondary {{ background: #2d3748; }}
  .group {{ background: #1a202c; border: 1px solid #2d3748; border-radius: 10px; padding: 16px; margin-bottom: 20px; }}
  .card {{ display: grid; grid-template-columns: 110px 1fr 220px; gap: 12px; align-items: center; padding: 10px; border-top: 1px solid #2d3748; }}
  .card:first-of-type {{ border-top: 0; }}
  audio {{ width: 100%; height: 36px; }}
  .reveal {{ display: none; font-size: 13px; color: #90cdf4; margin-top: 4px; }}
  .revealed .reveal {{ display: block; }}
  .rating {{ display: flex; gap: 6px; align-items: center; }}
  .rating input {{ width: 110px; }}
  pre {{ background: #0d1016; padding: 14px; border-radius: 8px; overflow-x: auto; white-space: pre-wrap; }}
  .meta {{ font-size: 13px; color: #a0aec0; margin-bottom: 10px; }}
</style>
</head>
<body>
<h1>voicepaw2 Exhaustive Blind Listening Test</h1>
<p class="meta">Each group compares randomized models converting the <strong>same unseen deep male clip</strong> into the <strong>same cute anime female</strong>. Rate 1–5 before clicking Reveal!</p>
<div class="controls">
  <select id="phaseFilter"><option value="all">All Phases</option><option value="phase_vocoder">Vocoder Assessment (so-vits / RVC / BigVGAN)</option><option value="phase3">Phase 3 (Content Encoders)</option><option value="phase4">Phase 4 (Heavy 155M / Objectives / Swappability / Anti-Male)</option></select>
  <button onclick="computeLeaderboard()">Compute Leaderboard</button>
  <button class="secondary" onclick="toggleReveal()">Toggle Reveal Labels</button>
  <button class="secondary" onclick="copyReport()">Copy Ratings Text</button>
</div>
<div id="leaderboard"></div>
<div id="app"></div>
<script>
const ITEMS = {data_json};
const RATINGS = JSON.parse(localStorage.getItem('vp2_blind_ratings_v1') || '{{}}');
let REVEALED = false;

function saveRating(id, val) {{
  RATINGS[id] = Number(val);
  localStorage.setItem('vp2_blind_ratings_v1', JSON.stringify(RATINGS));
  document.getElementById('val_' + id).textContent = val;
}}

function render() {{
  const pf = document.getElementById('phaseFilter').value;
  const filtered = ITEMS.filter(it => pf === 'all' || it.phase === pf);
  const groups = {{}};
  for (const it of filtered) {{ (groups[it.group] ||= []).push(it); }}
  const app = document.getElementById('app');
  app.className = REVEALED ? 'revealed' : '';
  app.innerHTML = '';
  for (const [gName, list] of Object.entries(groups)) {{
    const div = document.createElement('div');
    div.className = 'group';
    const ref = list[0];
    div.innerHTML = `<h2>${{gName}}</h2>
      <div class="meta">GT text: ${{ref.gt_text || '(none)'}}</div>
      ${{ref.src_audio ? `<div class="meta">Source deep male reference: <audio controls preload="none" src="${{ref.src_audio}}"></audio></div>` : ''}}`;
    list.forEach((it, idx) => {{
      const cur = RATINGS[it.id] ?? 3;
      const m = it.metrics || {{}};
      const mStr = `score=${{(m.vc_score??0).toFixed(1)}} anti=${{(m.anti_male_margin??0).toFixed(2)}} cer=${{((m.cer??0)*100).toFixed(0)}}% utmos=${{(m.utmos22??0).toFixed(2)}}`;
      const card = document.createElement('div');
      card.className = 'card';
      card.innerHTML = `
        <div><strong>Sample #${{idx+1}}</strong><div class="reveal">${{it.label}}<br/><small>${{mStr}}</small></div></div>
        <div><audio controls preload="none" src="${{it.audio}}"></audio></div>
        <div class="rating">
          <input type="range" min="1" max="5" step="0.5" value="${{cur}}" oninput="saveRating('${{it.id}}', this.value)" />
          <span id="val_${{it.id}}">${{cur}}</span> / 5
        </div>`;
      div.appendChild(card);
    }});
    app.appendChild(div);
  }}
}}

function toggleReveal() {{ REVEALED = !REVEALED; render(); }}

function buildReportText() {{
  const byLabel = {{}};
  for (const it of ITEMS) {{
    if (RATINGS[it.id] !== undefined) {{
      (byLabel[it.label] ||= []).push(RATINGS[it.id]);
    }}
  }}
  const rows = Object.entries(byLabel).map(([label, vals]) => ({{
    label, n: vals.length, avg: vals.reduce((a,b)=>a+b,0)/vals.length
  }})).sort((a,b)=>b.avg-a.avg);
  let txt = '=== voicepaw2 Blind Ratings Leaderboard ===\\n';
  for (const r of rows) {{
    txt += `${{r.avg.toFixed(2)}} / 5  (n=${{r.n}})  ${{r.label}}\\n`;
  }}
  return txt;
}}

function computeLeaderboard() {{
  const txt = buildReportText();
  document.getElementById('leaderboard').innerHTML = `<pre>${{txt}}</pre>`;
}}

function copyReport() {{
  const txt = buildReportText();
  navigator.clipboard?.writeText(txt);
  computeLeaderboard();
}}

document.getElementById('phaseFilter').addEventListener('change', render);
render();
</script>
</body>
</html>
"""
    html_path = gallery_dir / "blind_test.html"
    html_path.write_text(html_doc, encoding="utf-8")

    if hf_repo:
        hf_push_file(summary_path, f"{hf_prefix}/SUMMARY.md", repo_id=hf_repo)
        hf_push_folder(gallery_dir, f"{hf_prefix}/gallery", repo_id=hf_repo)
    logger.info("Built SUMMARY.md (%s) and blind_test.html (%s, %d blind clips)", summary_path, html_path, len(blind_items))
    return summary_path, html_path


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hf-repo", type=str, default=None)
    ap.add_argument("--hf-prefix", type=str, default="vast_bench_v1")
    args = ap.parse_args()
    build_summary_and_gallery(args.data_dir, args.out_dir, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix)


if __name__ == "__main__":
    main()
