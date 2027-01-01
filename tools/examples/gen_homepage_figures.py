"""Draw the README and homepage figures as editable SVG files.

Waveforms come from the saved N400 tutorial arrays in ``tools/examples/n400``.
Session counts are the published values in arXiv:2612.50781 (Table 1 and the
multistep paragraph). Run from any directory; only NumPy is needed.

    python tools/examples/gen_homepage_figures.py

``social-card.png`` is a 1280 x 640 browser rendering of ``social-card.svg``.
"""
from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tools" / "examples" / "n400"
OUT = ROOT / "docs" / "assets" / "home"

LIGHT = dict(bg="#ffffff", ink="#14212b", muted="#50606c", rule="#b9c6ce", grid="#edf2f4",
             grid2="#dbe5e9", band="#f6e3d6", related="#0072B2", unrelated="#C25400",
             none="#8a98a2", aea="#0b7468", without="#aab6be")
DARK = dict(bg="#0d1117", ink="#e9eff3", muted="#a3b1bb", rule="#44525d", grid="#161d24",
            grid2="#212b34", band="#3a2a20", related="#58b4e6", unrelated="#f0935a",
            none="#7d8b96", aea="#3db8a5", without="#66747f")
FONTS = {
    "en": "Arial, Helvetica, sans-serif",
    "zh-CN": "Arial, 'PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif",
    "ja": "Arial, 'Hiragino Sans', 'Yu Gothic', 'Noto Sans CJK JP', sans-serif",
}
TEXT = {
    "en": dict(
        zero="0 ms is the target word, not the prime", zero_n="0 ms = target word",
        window="Measure 300–500 ms", window_n="300–500 ms", baseline="Baseline −200 to 0 ms", baseline_n="Baseline",
        roi="Average CPz, Cz and Pz", related="Related", unrelated="Unrelated", diff="Unrelated − related", diff_n="Difference",
        mean="Mean −2.96 µV", sem="SEM 0.47, n = 20", ms="ms",
        trace_alt="N400 waveforms from 20 participants with the choices fixed by the recipe marked on them",
        with_="With AEA", without="Without AEA",
        rows=[("Correct result fields", "300 sessions per condition"), ("Complete deliveries", "300 sessions per condition"),
              ("Longer multistep workflows", "complete deliveries, 72 sessions per condition")],
        axis="Sessions passed (%)", results_alt="Sessions passed with and without AEA. Result fields 299 and 272 of 300. Complete deliveries 294 and 248 of 300. Multistep workflows 45 and 42 of 72."),
    "zh-CN": dict(
        zero="0 ms 对齐目标词，不是启动词", zero_n="0 ms 为目标词",
        window="测量 300–500 ms", window_n="300–500 ms", baseline="基线 −200 到 0 ms", baseline_n="基线",
        roi="取 CPz、Cz、Pz 的平均", related="相关", unrelated="无关", diff="无关 − 相关", diff_n="无关 − 相关",
        mean="均值 −2.96 µV", sem="SEM 0.47，n = 20", ms="ms",
        trace_alt="20 名参与者的 N400 波形，图上标出了配方规定的各项选择",
        with_="使用 AEA", without="不使用 AEA",
        rows=[("结果字段正确", "每组 300 次"), ("完整交付", "每组 300 次"), ("较长的多步骤流程", "完整交付，每组 72 次")],
        axis="通过的比例（%）", results_alt="使用与不使用 AEA 时通过的运行次数。结果字段 299 与 272（共 300）。完整交付 294 与 248（共 300）。多步骤流程 45 与 42（共 72）。"),
    "ja": dict(
        zero="0 msはプライムではなく標的語", zero_n="0 ms = 標的語",
        window="300–500 msを測定", window_n="300–500 ms", baseline="ベースライン −200〜0 ms", baseline_n="ベースライン",
        roi="CPz、Cz、Pzを平均", related="関連語", unrelated="無関連語", diff="無関連 − 関連", diff_n="無関連 − 関連",
        mean="平均 −2.96 µV", sem="SEM 0.47、n = 20", ms="ms",
        trace_alt="20名のN400波形に、レシピが定める設定を書き込んだ図",
        with_="AEAあり", without="AEAなし",
        rows=[("結果項目が正しい", "各条件300セッション"), ("全項目に合格した成果物", "各条件300セッション"), ("長い多段階ワークフロー", "全項目に合格した成果物、各条件72セッション")],
        axis="合格したセッション（%）", results_alt="AEAありとなしで合格したセッション数。結果項目は300中299と272。全項目に合格した成果物は300中294と248。多段階ワークフローは72中45と42。"),
}
# Header map: what a study needs, the AEA procedure, the skills that carry it, and how it is checked.
# Every skill in skills/ appears once.
ROWS = [
    ("plan", ["eeg-recipe", "eeg-pipeline"]),
    ("data", ["eeg-bids", "eeg-qc", "eeg-preprocess", "eeg-ica", "eeg-epoch"]),
    ("rule", ["eeg-erp", "eeg-tfr", "eeg-spectral", "eeg-connectivity", "eeg-microstate", "eeg-complexity",
              "eeg-source", "eeg-stats", "eeg-group-compare", "eeg-decoding", "eeg-behavior"]),
    ("out", ["eeg-figure", "eeg-methods-text", "eeg-report", "eeg-audit"]),
]
TINT = dict(plan=("#eadff2", "#4b3660"), data=("#f7e6cf", "#574325"), rule=("#d5ebe7", "#1f5046"), out=("#dce5f5", "#2f4670"))
MAP = {
    "en": dict(
        alt="Table matching four needs of an EEG study to the AEA procedure, its skills and how they are checked. Fixed scientific choices come from a plan the researcher approves. Clean recordings come from import, quality control, filtering, ICA and epoching. Preprocessing and epoching were compared with other toolboxes through the final ERP amplitudes, and the others had known-input tests. Stated numerical rules cover ERP, spectra, connectivity, statistics and more. Selected operations were tested numerically, while group comparison and behavior had interface checks only. Results others can check are figures, methods text, a report and an audit. Saved scripts can be rerun, and the audit and figure checks were tried on planted errors.",
        head=["A study needs", "AEA procedure", "Skills (eeg-…)", "How it is checked"],
        need=[["Fixed scientific", "choices"], ["Clean, well-described", "recordings"], ["Stated numerical", "rules"], ["Results others", "can check"]],
        do=[["Dataset brief and", "analysis plan"], ["Import, quality control,", "filtering, ICA, epochs"], ["ERP, time-frequency, spectra,", "connectivity, statistics, more"], ["Figures, methods text,", "report and audit"]],
        check=[["The researcher approves", "the plan first"], ["preprocess, epoch: final ERP", "amplitudes vs other toolboxes.", "Others: known-input tests"], ["Selected operations tested", "numerically. group-compare and", "behavior: interface checks only"], ["Saved scripts can be rerun.", "Audit and figure checks", "tried on planted errors"]]),
    "zh-CN": dict(
        alt="总览表，列出 EEG 研究的四项需要，以及对应的 AEA 流程、技能和检查方式。事先定好的科学选择写进方案，由研究者批准。干净、说明清楚的脑电数据对应导入、质控、滤波、ICA 和分段，其中预处理和分段的最终 ERP 幅值与其他工具箱比较过，其余用已知输入测试过。写明的数值规则覆盖 ERP、频谱、连接性、统计等分析，部分运算做过数值测试，组间比较和行为分析只做过接口检查。别人能核对的结果包括图、方法文字、报告和审阅，脚本可以重跑，审阅和图检查用人为植入的错误测试过。",
        head=["研究需要", "AEA 的流程", "对应技能（eeg-…）", "怎么检查"],
        need=[["事先定好的", "科学选择"], ["干净、说明清楚的", "脑电数据"], ["写明的数值规则"], ["别人能核对的结果"]],
        do=[["数据说明和分析方案"], ["导入、质控、滤波、", "ICA、分段"], ["ERP、时频、频谱、", "连接性、统计等"], ["图、方法文字、", "报告和审阅"]],
        check=[["研究者先批准方案"], ["preprocess、epoch 的 ERP", "幅值与其他工具箱比较过，", "其余用已知输入测试过"], ["部分运算做过数值测试，", "group-compare 和 behavior", "只做过接口检查"], ["脚本可以重跑，", "审阅和图检查用人为", "植入的错误测试过"]]),
    "ja": dict(
        alt="EEG研究に必要な4つのことと、対応するAEAの手順、スキル、確かめ方をまとめた表。科学的な選択は、研究者が承認する計画で固定する。ノイズが少なく説明の整った記録には、読み込み、品質確認、フィルタ、ICA、エポック化が対応する。前処理とエポック化は最終的なERP振幅をほかのツールボックスと比較し、残りは既知の入力で検査した。明記された数値の決まりはERP、スペクトル、結合性、統計などを扱う。一部の演算は数値で検査し、群間比較と行動解析はインターフェースの検査のみ。ほかの人が確かめられる結果は図、方法欄の文章、報告、監査。スクリプトは再実行でき、監査と図の検査は誤りを仕込んで動作を確認した。",
        head=["研究に必要なこと", "AEAの手順", "スキル（eeg-…）", "確かめ方"],
        need=[["科学的な選択の", "固定"], ["ノイズが少なく、", "説明の整った記録"], ["明記された", "数値の決まり"], ["ほかの人が", "確かめられる結果"]],
        do=[["データの説明と", "解析計画"], ["読み込み、品質確認、", "フィルタ、ICA、エポック"], ["ERP、時間周波数、", "スペクトル、結合性、統計など"], ["図、方法欄の文章、", "報告、監査"]],
        check=[["研究者が先に", "計画を承認"], ["preprocessとepochは", "ERP振幅を他ツールと比較。", "ほかは既知の入力で検査"], ["一部の演算を数値で検査。", "group-compareとbehaviorは", "インターフェースの検査のみ"], ["スクリプトは再実行可能。", "監査と図の検査は", "誤りを仕込んで動作を確認"]]),
}
COUNTS = [(299, 272, 300), (294, 248, 300), (45, 42, 72)]


def load():
    d = np.load(DATA / "recipe_case_figure_data.npz")
    related, unrelated = d["related_roi_uV"].mean(1), d["unrelated_roi_uV"].mean(1)
    waves = {}
    for name, x in (("related", related), ("unrelated", unrelated), ("diff", unrelated - related)):
        waves[name] = (x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x)))
    result = json.loads((DATA / "recipe_case_results.json").read_text(encoding="utf-8-sig"))["results"]
    # The labels are typed per language, so stop if they no longer match the saved result.
    assert f"{result['grand_mean_uV']:.2f}" == "-2.96" and f"{result['sem_uV']:.2f}" == "0.47"
    return d["times"] * 1000, waves, result["grand_mean_uV"]


TIMES, WAVES, MEAN = load()


def txt(x, y, s, size, fill, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>'


def line(x1, y1, x2, y2, stroke, width=1.0, extra=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}" {extra}/>'


def rect(x, y, w, h, fill, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" {extra}/>'


def poly(xs, ys, stroke, width):
    return f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, ys))}" fill="none" stroke="{stroke}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>'


def svg(name, w, h, body, lang, alt, bg):
    OUT.mkdir(parents=True, exist_ok=True)
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{escape(alt, {chr(34): "&quot;"})}" font-family="{FONTS[lang]}">')
    (OUT / name).write_text("\n".join([head, rect(0, 0, w, h, bg), *body, "</svg>"]) + "\n", encoding="utf-8", newline="\n")


def waves(px, py, c, sem=True, widths=(2, 2, 3.4)):
    out = []
    for name, color, width in zip(("related", "unrelated", "diff"), (c["related"], c["unrelated"], c["ink"]), widths):
        m, s = WAVES[name]
        if sem:
            pts = [*zip(px(TIMES), py(m + s)), *zip(px(TIMES)[::-1], py(m - s)[::-1])]
            out.append(f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="{color}" opacity="0.13"/>')
    for name, color, width in zip(("related", "unrelated", "diff"), (c["related"], c["unrelated"], c["ink"]), widths):
        out.append(poly(px(TIMES), py(WAVES[name][0]), color, width))
    return out


def trace(lang, narrow):
    c, t = LIGHT, TEXT[lang]
    w, h = (390, 430) if narrow else (1200, 500)
    x0, x1, y0, y1 = (34, 380, 74, 380) if narrow else (56, 1180, 62, 448)
    fs = 13 if narrow else 17
    px = lambda v: x0 + (np.asarray(v, float) + 200) / 1000 * (x1 - x0)
    py = lambda v: y1 - (np.asarray(v, float) + 5) / 10.5 * (y1 - y0)
    b = []
    for ms in range(-200, 801, 50 if not narrow else 100):
        b.append(line(px(ms), y0, px(ms), y1, c["grid2"] if ms % 100 == 0 else c["grid"]))
    for uv in range(-5, 6):
        b.append(line(x0, py(uv), x1, py(uv), c["grid2"]))
    b.append(rect(px(300), y0, px(500) - px(300), y1 - y0, c["band"]))
    b.append(rect(px(-200), y1 - 7, px(0) - px(-200), 7, c["none"]))
    b.append(line(x0, py(0), x1, py(0), c["none"]))
    b.append(line(px(0), y0 - 8, px(0), y1, c["ink"], 1.4, 'stroke-dasharray="5 4"'))
    b += waves(px, py, c, widths=(1.8, 1.8, 2.8) if narrow else (2.2, 2.2, 3.6))
    b.append(line(px(300), py(MEAN), px(500), py(MEAN), c["unrelated"], 2, 'stroke-dasharray="3 3"'))
    for uv in (-4, -2, 0, 2, 4):
        b.append(txt(x0 - 7, py(uv) + 4, str(uv).replace("-", "−"), 12 if narrow else 14, c["muted"], "end"))
    for ms in (-200, 0, 200, 400, 600, 800):
        b.append(txt(min(px(ms), x1 - 4 if narrow else 1e9), y1 + 20, str(ms).replace("-", "−"), 12 if narrow else 14, c["muted"], "end" if narrow and ms == 800 else "middle"))
    b.append(txt(x0 - 7, y0 - 10, "µV", 12 if narrow else 14, c["muted"], "end"))
    b.append(txt(px(700), y1 + 20, t["ms"], 12 if narrow else 14, c["muted"], "middle"))
    if narrow:
        b.append(txt(px(0) + 6, 26, t["zero_n"], fs, c["ink"], "middle", 700))
        b.append(line(px(0), 32, px(0), y0 - 8, c["ink"], 1.4))
        b.append(txt(px(400), y0 - 10, t["window_n"], fs, c["unrelated"], "middle", 700))
        b.append(txt(px(-195), y1 - 14, t["baseline_n"], fs - 3 if lang == "ja" else fs - 1, c["ink"], "start", 700))
        b.append(txt(px(292), py(3.0), t["related"], fs, c["related"], "end", 700))
        b.append(txt(px(660), py(3.05), t["unrelated"], fs, c["unrelated"], "middle", 700))
        b.append(txt(px(515), py(-2.5), t["diff_n"], fs, c["ink"], "start", 700))
        b.append(txt(px(515), py(-3.15), t["mean"], fs, c["ink"]))
        b.append(txt(px(515), py(-3.8), t["sem"], fs - 1, c["muted"]))
        b.append(txt(x0, h - 6, t["roi"], fs, c["muted"]))
    else:
        b.append(txt(px(0) + 10, y0 + 20, t["zero"], fs, c["ink"], "start", 700))
        b.append(txt(px(400), y0 - 14, t["window"], fs, c["unrelated"], "middle", 700))
        b.append(txt(px(-196), y1 - 16, t["baseline"], fs, c["ink"], "start", 700))
        b.append(txt(px(290), py(2.75), t["related"], fs, c["related"], "end", 700))
        b.append(txt(px(640), py(3.0), t["unrelated"], fs, c["unrelated"], "middle", 700))
        b.append(txt(px(262), py(-2.6), t["diff"], fs, c["ink"], "end", 700))
        b.append(txt(px(262), py(-3.25), t["roi"], fs - 2, c["muted"], "end"))
        b.append(txt(px(512), py(-3.0), t["mean"], 25, c["ink"], "start", 700))
        b.append(txt(px(512), py(-3.65), t["sem"], fs - 2, c["muted"]))
    svg(f"trace-{lang}{'-narrow' if narrow else ''}.svg", w, h, b, lang, t["trace_alt"], c["bg"])


def overview(lang, dark):
    c, t = DARK if dark else LIGHT, MAP[lang]
    heights, gap, top = (70, 78, 104, 78), 8, 42
    cols = [(0, 196), (204, 246), (458, 274), (740, 220)]
    w, h = 960, top + sum(heights) + 3 * gap + 2
    b = [txt(x + cw / 2, 25, title, 18, c["ink"], "middle", 700) for (x, cw), title in zip(cols, t["head"])]

    def block(x, cw, y, rh, words, size, weight=400, pitch=20):
        for k, part in enumerate(words):
            b.append(txt(x + cw / 2, y + rh / 2 + size * 0.35 + (k - (len(words) - 1) / 2) * pitch, part, size, c["ink"], "middle", weight))

    y = top
    for i, ((key, skills), rh) in enumerate(zip(ROWS, heights)):
        fill = TINT[key][dark]
        b.append(rect(cols[0][0], y, cols[0][1], rh, fill))
        for x, cw in cols[1:]:
            b.append(rect(x + 1.5, y + 1.5, cw - 3, rh - 3, "none", f'stroke="{fill}" stroke-width="3"'))
        block(*cols[0], y, rh, t["need"][i], 17, 700, 22)
        block(*cols[1], y, rh, t["do"][i], 16)
        per = 3 if len(skills) > 5 else 2 if len(skills) != 5 else 3
        block(*cols[2], y, rh, [" · ".join(s[4:] for s in skills[k:k + per]) for k in range(0, len(skills), per)], 15.5)
        block(*cols[3], y, rh, t["check"][i], 14.5, pitch=19)
        y += rh + gap
    svg(f"overview-{lang}-{'dark' if dark else 'light'}.svg", w, h, b, lang, t["alt"], c["bg"])


def overview_narrow(lang, dark):
    c, t = DARK if dark else LIGHT, MAP[lang]
    join = " " if lang == "en" else ""
    b, y = [], 0
    for i, (key, skills) in enumerate(ROWS):
        fill = TINT[key][dark]
        per = 2 if len(skills) == 4 else 3
        names = [" · ".join(s[4:] for s in skills[k:k + per]) for k in range(0, len(skills), per)]
        parts = list(zip(t["head"][1:], (t["do"][i], names, t["check"][i])))
        rh = 36 + sum(20 * len(words) + 10 for _, words in parts) + 8
        b += [rect(1.5, y + 1.5, 387, rh - 3, "none", f'stroke="{fill}" stroke-width="3"'), rect(0, y, 390, 36, fill),
              txt(12, y + 24, join.join(t["need"][i]), 17, c["ink"], weight=700)]
        yy = y + 60
        for label, words in parts:
            b.append(txt(12, yy, label, 13, c["muted"]))
            b += [txt(130, yy + 20 * k, part, 14.5, c["ink"]) for k, part in enumerate(words)]
            yy += 20 * len(words) + 10
        y += rh + 10
    svg(f"overview-{lang}-narrow-{'dark' if dark else 'light'}.svg", 390, y - 10, b, lang, t["alt"], c["bg"])


def results_narrow(lang, dark):
    c, t = DARK if dark else LIGHT, TEXT[lang]
    px = lambda v: 1 + v / 100 * 255
    b = [rect(0, 6, 14, 14, c["aea"]), txt(22, 19, t["with_"], 15, c["ink"]),
         rect(150, 6, 14, 14, c["without"]), txt(172, 19, t["without"], 15, c["ink"])]
    for i, ((label, note), (a, n, total)) in enumerate(zip(t["rows"], COUNTS)):
        y = 40 + i * 116
        b += [txt(0, y + 14, label, 16, c["ink"], weight=700), txt(0, y + 34, note, 13, c["muted"])]
        for v in (25, 50, 75, 100):
            b.append(line(px(v), y + 42, px(v), y + 98, c["grid2"]))
        for k, (v, color) in enumerate(((a, c["aea"]), (n, c["without"]))):
            b += [rect(px(0), y + 44 + k * 27, px(100 * v / total) - px(0), 23, color),
                  txt(266, y + 61 + k * 27, f"{v}/{total}", 16, c["ink"], weight=700 if k == 0 else 400),
                  txt(388, y + 61 + k * 27, f"{100 * v / total:.1f}%", 14, c["muted"], "end")]
        b.append(line(px(0), y + 42, px(0), y + 98, c["muted"]))
    b += [txt(px(v), 402, str(v), 13, c["muted"], "start" if v == 0 else "middle") for v in (0, 25, 50, 75, 100)]
    b.append(txt(px(50), 422, t["axis"], 13, c["muted"], "middle"))
    svg(f"results-{lang}-narrow-{'dark' if dark else 'light'}.svg", 390, 430, b, lang, t["results_alt"], c["bg"])


def results(lang, dark):
    c, t = DARK if dark else LIGHT, TEXT[lang]
    w, h, x0, x1 = 960, 330, 330, 800
    px = lambda v: x0 + v / 100 * (x1 - x0)
    b = [rect(x0, 8, 14, 14, c["aea"]), txt(x0 + 22, 21, t["with_"], 16, c["ink"]),
         rect(x0 + 160, 8, 14, 14, c["without"]), txt(x0 + 182, 21, t["without"], 16, c["ink"])]
    for v in (0, 25, 50, 75, 100):
        b += [line(px(v), 38, px(v), 288, c["grid2"]), txt(px(v), 306, str(v), 14, c["muted"], "middle")]
    for i, ((label, note), (a, n, total)) in enumerate(zip(t["rows"], COUNTS)):
        y = 50 + i * 82
        words = note.split("，" if "，" in note else "、" if "、" in note else ", ")
        b.append(txt(0, y + 16, label, 18, c["ink"], weight=700))
        for k, part in enumerate(words):
            b.append(txt(0, y + 37 + 18 * k, part, 14, c["muted"]))
        for k, (v, color) in enumerate(((a, c["aea"]), (n, c["without"]))):
            b.append(rect(x0, y + k * 28, px(100 * v / total) - x0, 24, color))
            b.append(txt(812, y + k * 28 + 18, f"{v}/{total}", 18, c["ink"], weight=700 if k == 0 else 400))
            b.append(txt(892, y + k * 28 + 18, f"{100 * v / total:.1f}%", 16, c["muted"]))
    b += [line(x0, 38, x0, 288, c["muted"]), txt((x0 + x1) / 2, 326, t["axis"], 14, c["muted"], "middle")]
    svg(f"results-{lang}-{'dark' if dark else 'light'}.svg", w, h, b, lang, t["results_alt"], c["bg"])


def social():
    c = LIGHT
    b = [rect(0, 0, 1280, 12, c["aea"]), txt(640, 196, "AEA", 190, c["ink"], "middle", 700),
         txt(640, 250, "Auto EEG Analysis", 32, c["muted"], "middle"),
         txt(640, 322, "Give your coding agent an EEG procedure to follow", 44, c["ink"], "middle", 700)]
    cards = [("You decide", "#9a4bb0", ["Question and events", "Approval of the plan"]),
             ("Your agent runs AEA", c["aea"], ["22 skills, 10 recipes", "Computes with MNE-Python"]),
             ("You keep", "#1c3a6b", ["Scripts and statistics", "Figures and methods text"])]
    for i, (title, color, items) in enumerate(cards):
        x = 64 + i * 400
        b += [rect(x, 384, 352, 176, "#ffffff", f'stroke="{c["grid2"]}" stroke-width="2"'), rect(x, 384, 352, 7, color),
              txt(x + 176, 438, title, 29, color, "middle", 700)]
        b += [txt(x + 176, 484 + 38 * k, item, 24, c["ink"], "middle") for k, item in enumerate(items)]
        if i < 2:
            b += [line(x + 358, 472, x + 386, 472, c["muted"], 3), f'<path d="M{x + 382} 463 L{x + 395} 472 L{x + 382} 481 Z" fill="{c["muted"]}"/>']
    b.append(txt(640, 608, "arXiv:2612.50781", 22, c["muted"], "middle"))
    svg("social-card.svg", 1280, 640, b, "en", "AEA, Auto EEG Analysis: give your coding agent an EEG procedure to follow", c["bg"])


def icon():
    keep = (TIMES >= 150) & (TIMES <= 650)
    x = 5 + (TIMES[keep] - 150) / 500 * 54
    y = 14 - WAVES["diff"][0][keep] / 3.7 * 38
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "icon.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">' + rect(0, 0, 64, 64, LIGHT["ink"], 'rx="10"')
        + line(5, 14, 59, 14, "#6f818d", 2) + poly(x, y, "#ffffff", 6) + "</svg>\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    for language in TEXT:
        trace(language, False), trace(language, True)
        for theme in (False, True):
            overview(language, theme), results(language, theme)
            overview_narrow(language, theme), results_narrow(language, theme)
    social(), icon()
    print(f"Wrote {len(list(OUT.glob('*.svg')))} SVG files to {OUT}")
