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
             panel="#f3f7f8", none="#8a98a2")
DARK = dict(bg="#0d1117", ink="#e9eff3", muted="#a3b1bb", rule="#44525d", grid="#161d24",
            grid2="#212b34", band="#3a2a20", related="#58b4e6", unrelated="#f0935a",
            panel="#151c23", none="#7d8b96")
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
        you="You decide", agent="Your agent runs", keep="You keep",
        you_items=["Research question", "What each event means", "Electrodes and window", "Approval of the plan"],
        agent_items=["Reads the AEA recipe and skills", "Writes the analysis script", "Computes with MNE-Python", "Checks values and files"],
        keep_items=["Scripts you can rerun", "Numbers and statistics", "Figures", "Methods text"],
        plan="approved plan", out="saved outputs", wave="Tutorial output, 20 participants",
        overview_alt="Overview: you decide and approve the plan, the agent follows AEA and runs it, you keep the scripts and results",
        with_="With AEA", without="Without AEA",
        rows=[("Correct result fields", "300 sessions per condition"), ("Complete deliveries", "300 sessions per condition"),
              ("Longer multistep workflows", "complete deliveries, 72 sessions per condition")],
        axis="Sessions passed (%)", results_alt="Sessions passed with and without AEA. Result fields 299 and 272 of 300. Complete deliveries 294 and 248 of 300. Multistep workflows 45 and 42 of 72.",
        tag=["Give your coding agent", "an EEG procedure to follow"], sub="22 skills and 10 study recipes for Codex and Claude Code"),
    "zh-CN": dict(
        zero="0 ms 对齐目标词，不是启动词", zero_n="0 ms 为目标词",
        window="测量 300–500 ms", window_n="300–500 ms", baseline="基线 −200 到 0 ms", baseline_n="基线",
        roi="取 CPz、Cz、Pz 的平均", related="相关", unrelated="无关", diff="无关 − 相关", diff_n="无关 − 相关",
        mean="均值 −2.96 µV", sem="SEM 0.47，n = 20", ms="ms",
        trace_alt="20 名参与者的 N400 波形，图上标出了配方规定的各项选择",
        you="你来决定", agent="编程助手执行", keep="你会得到",
        you_items=["研究问题", "每个事件码的含义", "电极和时间窗", "批准分析方案"],
        agent_items=["读取 AEA 的配方和技能", "编写分析脚本", "用 MNE-Python 计算", "核对数值和文件"],
        keep_items=["可以重跑的脚本", "数值和统计结果", "图", "方法部分的文字"],
        plan="批准的方案", out="保存的结果", wave="教程输出，20 名参与者",
        overview_alt="总览：你做决定并批准方案，编程助手按 AEA 执行，你得到脚本和结果",
        with_="使用 AEA", without="不使用 AEA",
        rows=[("结果字段正确", "每组 300 次"), ("完整交付", "每组 300 次"), ("较长的多步骤流程", "完整交付，每组 72 次")],
        axis="通过的比例（%）", results_alt="使用与不使用 AEA 时通过的运行次数。结果字段 299 与 272（共 300）。完整交付 294 与 248（共 300）。多步骤流程 45 与 42（共 72）。"),
    "ja": dict(
        zero="0 msはプライムではなく標的語", zero_n="0 ms = 標的語",
        window="300–500 msを測定", window_n="300–500 ms", baseline="ベースライン −200〜0 ms", baseline_n="ベースライン",
        roi="CPz、Cz、Pzを平均", related="関連語", unrelated="無関連語", diff="無関連 − 関連", diff_n="無関連 − 関連",
        mean="平均 −2.96 µV", sem="SEM 0.47、n = 20", ms="ms",
        trace_alt="20名のN400波形に、レシピが定める設定を書き込んだ図",
        you="研究者が決める", agent="エージェントが実行", keep="手元に残るもの",
        you_items=["研究の問い", "各イベントの意味", "電極と時間窓", "解析計画の承認"],
        agent_items=["AEAのレシピとスキルを読む", "解析スクリプトを書く", "MNE-Pythonで計算する", "数値とファイルを確かめる"],
        keep_items=["再実行できるスクリプト", "数値と統計結果", "図", "方法欄の文章"],
        plan="承認済みの計画", out="保存された出力", wave="チュートリアルの出力、20名",
        overview_alt="概要：研究者が計画を決めて承認し、エージェントがAEAに沿って実行し、スクリプトと結果が残る",
        with_="AEAあり", without="AEAなし",
        rows=[("結果項目が正しい", "各条件300セッション"), ("全項目に合格した成果物", "各条件300セッション"), ("長い多段階ワークフロー", "全項目に合格した成果物、各条件72セッション")],
        axis="合格したセッション（%）", results_alt="AEAありとなしで合格したセッション数。結果項目は300中299と272。全項目に合格した成果物は300中294と248。多段階ワークフローは72中45と42。"),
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
    c, t = DARK if dark else LIGHT, TEXT[lang]
    w, h = 960, 372
    cols = [(0, 246), (322, 302), (700, 260)]
    b = []
    for (x, cw), title, items, color in zip(cols, (t["you"], t["agent"], t["keep"]),
                                            (t["you_items"], t["agent_items"], t["keep_items"]),
                                            (c["unrelated"], c["related"], c["ink"])):
        b.append(rect(x, 12, cw, 4, color))
        b.append(txt(x, 50, title, 24, c["ink"], weight=700))
        for i, item in enumerate(items):
            y = 90 + i * 34
            b.append(txt(x, y, item, 18, c["ink"]))
            b.append(line(x, y + 11, x + cw, y + 11, c["rule"], 0.8))
    for xa, xb, label in ((250, 318, t["plan"]), (628, 696, t["out"])):
        b.append(line(xa, 44, xb - 7, 44, c["muted"], 1.8))
        b.append(f'<path d="M{xb - 9} 38 L{xb} 44 L{xb - 9} 50 Z" fill="{c["muted"]}"/>')
    px = lambda v: (np.asarray(v, float) + 200) / 1000 * 960
    py = lambda v: 352 - (np.asarray(v, float) + 4.3) / 9.4 * 112
    b.append(rect(px(300), 236, px(500) - px(300), 118, c["band"]))
    b.append(line(0, py(0), 960, py(0), c["rule"]))
    b += waves(px, py, c, widths=(1.8, 1.8, 3))
    b.append(txt(px(400), 368, "300–500 ms", 14, c["muted"], "middle"))
    b.append(txt(0, 368, t["wave"], 14, c["muted"]))
    b.append(txt(px(292), 266, t["related"], 15, c["related"], "end", 700))
    b.append(txt(px(640), 262, t["unrelated"], 15, c["unrelated"], "start", 700))
    b.append(txt(px(530), 346, t["diff"], 15, c["ink"], "start", 700))
    svg(f"overview-{lang}-{'dark' if dark else 'light'}.svg", w, h, b, lang, t["overview_alt"], c["bg"])


def results(lang, dark):
    c, t = DARK if dark else LIGHT, TEXT[lang]
    w, h, x0, x1 = 960, 330, 330, 800
    px = lambda v: x0 + v / 100 * (x1 - x0)
    b = [rect(x0, 8, 14, 14, c["related"]), txt(x0 + 22, 21, t["with_"], 16, c["ink"]),
         rect(x0 + 160, 8, 14, 14, c["none"]), txt(x0 + 182, 21, t["without"], 16, c["ink"])]
    for v in (0, 25, 50, 75, 100):
        b += [line(px(v), 38, px(v), 288, c["grid2"]), txt(px(v), 306, str(v), 14, c["muted"], "middle")]
    for i, ((label, note), (a, n, total)) in enumerate(zip(t["rows"], COUNTS)):
        y = 50 + i * 82
        words = note.split("，" if "，" in note else "、" if "、" in note else ", ")
        b.append(txt(0, y + 16, label, 18, c["ink"], weight=700))
        for k, part in enumerate(words):
            b.append(txt(0, y + 37 + 18 * k, part, 14, c["muted"]))
        for k, (v, color) in enumerate(((a, c["related"]), (n, c["none"]))):
            b.append(rect(x0, y + k * 28, px(100 * v / total) - x0, 24, color))
            b.append(txt(812, y + k * 28 + 18, f"{v}/{total}", 18, c["ink"], weight=700 if k == 0 else 400))
            b.append(txt(892, y + k * 28 + 18, f"{100 * v / total:.1f}%", 16, c["muted"]))
    b += [line(x0, 38, x0, 288, c["muted"]), txt((x0 + x1) / 2, 326, t["axis"], 14, c["muted"], "middle")]
    svg(f"results-{lang}-{'dark' if dark else 'light'}.svg", w, h, b, lang, t["results_alt"], c["bg"])


def social():
    c, t = LIGHT, TEXT["en"]
    px = lambda v: (np.asarray(v, float) + 200) / 1000 * 1280
    py = lambda v: 600 - (np.asarray(v, float) + 4.3) / 9.4 * 290
    b = [line(px(ms), 0, px(ms), 640, c["grid"]) for ms in range(-150, 800, 50)]
    b += [line(0, y, 1280, y, c["grid"]) for y in range(0, 640, 64)]
    b += [rect(px(300), 300, px(500) - px(300), 340, c["band"]), line(0, py(0), 1280, py(0), c["none"])]
    b += waves(px, py, c, widths=(3, 3, 6))
    b += [txt(64, 84, "Auto EEG Analysis", 34, c["related"], weight=700),
          txt(64, 166, t["tag"][0], 66, c["ink"], weight=700), txt(64, 240, t["tag"][1], 66, c["ink"], weight=700),
          txt(64, 290, t["sub"], 28, c["muted"]),
          txt(1240, 622, "N400 tutorial, 20 ERP CORE participants", 18, c["muted"], "end")]
    svg("social-card.svg", 1280, 640, b, "en", "Auto EEG Analysis: give your coding agent an EEG procedure to follow", c["bg"])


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
    social(), icon()
    print(f"Wrote {len(list(OUT.glob('*.svg')))} SVG files to {OUT}")
