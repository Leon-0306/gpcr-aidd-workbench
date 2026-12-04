import os
import tempfile
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from rdkit import Chem
from rdkit.Chem import Draw

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PPTX = r"C:\Users\NYOL\OneDrive - Novo Nordisk\1 NYOL-Experiments result\NYOL\10 AIDD study\Slides\LogD_Guard_REINVENT4_Workflow_Report.pptx"

# 配色方案：深海蓝 + 科技青 + 琥珀金 + 浅灰卡片
NAVY = RGBColor(15, 39, 68)
DARK_SLATE = RGBColor(30, 41, 59)
TEAL = RGBColor(13, 148, 136)
BLUE = RGBColor(37, 99, 235)
AMBER = RGBColor(217, 119, 6)
RED = RGBColor(220, 38, 38)
GREEN = RGBColor(22, 163, 74)
MUTED = RGBColor(100, 116, 139)
LIGHT_BG = RGBColor(248, 250, 252)
CARD_BG = RGBColor(255, 255, 255)
BORDER = RGBColor(203, 213, 225)
WHITE = RGBColor(255, 255, 255)

FONT_CN = "Microsoft YaHei"


def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title_text, subtitle_text, page_num):
    # 顶部细条
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    # 标题
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.22), Inches(11.5), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.name = FONT_CN
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = NAVY

    # 副标题
    sb = slide.shapes.add_textbox(Inches(0.6), Inches(0.75), Inches(11.8), Inches(0.35))
    stf = sb.text_frame
    stf.word_wrap = True
    stf.margin_left = stf.margin_top = stf.margin_right = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    sp.text = subtitle_text
    sp.font.name = FONT_CN
    sp.font.size = Pt(12.5)
    sp.font.color.rgb = MUTED

    # 页码
    pb = slide.shapes.add_textbox(Inches(12.2), Inches(7.1), Inches(0.8), Inches(0.28))
    ptf = pb.text_frame
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pp.text = f"{page_num} / 12"
    pp.font.name = FONT_CN
    pp.font.size = Pt(10)
    pp.font.color.rgb = MUTED

    # 底部来源脚标
    fb = slide.shapes.add_textbox(Inches(0.6), Inches(7.1), Inches(10.5), Inches(0.28))
    ftf = fb.text_frame
    fp = ftf.paragraphs[0]
    fp.text = "LogD-Guard × REINVENT 4 × AutoDock Vina | Local AIDD Workflow Report"
    fp.font.name = FONT_CN
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED


def add_card(slide, left, top, width, height, border_color=BORDER, fill_color=CARD_BG, accent_top=None):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    card.line.color.rgb = border_color
    card.line.width = Pt(1)
    if accent_top is not None:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left + 0.08), Inches(top), Inches(width - 0.16), Inches(0.06))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_top
        bar.line.fill.background()
    return card


def add_bullets(slide, left, top, width, height, items, font_size=13, space_after=6):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        if lead:
            r1 = p.add_run()
            r1.text = f"• {lead}："
            r1.font.name = FONT_CN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_CN
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = DARK_SLATE
        else:
            r1 = p.add_run()
            r1.text = f"• {body}"
            r1.font.name = FONT_CN
            r1.font.size = Pt(font_size)
            r1.font.color.rgb = DARK_SLATE
    return tb


def add_card_title(slide, left, top, width, title, color=NAVY, size=15):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(0.38))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_CN
    p.font.size = Pt(size)
    p.font.bold = True
    p.font.color.rgb = color
    return tb


def add_kpi_box(slide, left, top, width, height, value, label, color=TEAL):
    add_card(slide, left, top, width, height, border_color=color, fill_color=CARD_BG, accent_top=color)
    tb = slide.shapes.add_textbox(Inches(left + 0.1), Inches(top + 0.14), Inches(width - 0.2), Inches(height - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.text = value
    p1.font.name = FONT_CN
    p1.font.size = Pt(22)
    p1.font.bold = True
    p1.font.color.rgb = color
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(3)
    p2.text = label
    p2.font.name = FONT_CN
    p2.font.size = Pt(10.5)
    p2.font.color.rgb = MUTED


def add_image_fit(slide, img_path, left, top, max_w, max_h):
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    ratio = min(max_w / w_px, max_h / h_px)
    w_in = w_px * ratio
    h_in = h_px * ratio
    x_in = left + (max_w - w_in) / 2
    y_in = top + (max_h - h_in) / 2
    slide.shapes.add_picture(img_path, Inches(x_in), Inches(y_in), width=Inches(w_in), height=Inches(h_in))


def render_mol_png(smiles, out_path, size=(420, 280)):
    mol = Chem.MolFromSmiles(smiles)
    img = Draw.MolToImage(mol, size=size)
    img.save(out_path)
    return out_path


def style_table_cell(cell, text, bold=False, font_size=11, color=DARK_SLATE, bg_color=None, align=PP_ALIGN.LEFT):
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    if bg_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg_color
    tf = cell.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = align
    p.text = text
    p.font.name = FONT_CN
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    with tempfile.TemporaryDirectory() as tmpdir:
        # 预渲染关键分子 2D 图
        mol_imgs = {
            "denovo_top": render_mol_png("COc1ccc(OC)c(CN2CCc3cc(C)ccc3C2)c1", os.path.join(tmpdir, "denovo_top.png")),
            "ibuprofen": render_mol_png("CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", os.path.join(tmpdir, "ibuprofen.png")),
            "top6": render_mol_png("CC(C)c1ccc(C[C@H](O)Cc2ccc(C(C)C(=O)O)cc2)cc1", os.path.join(tmpdir, "top6.png")),
            "top4": render_mol_png("CC(C)Cc1cccc(Cl)c1-c1ccc(C(C)C(=O)O)cc1", os.path.join(tmpdir, "top4.png")),
            "top3": render_mol_png("CC(C)Cc1ccc([C@@H](C)C(N)=O)cc1", os.path.join(tmpdir, "top3.png")),
        }

        # ==========================================================
        # Slide 1: Cover
        # ==========================================================
        s1 = prs.slides.add_slide(blank)
        set_slide_bg(s1, NAVY)

        accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.55), Inches(1.1), Inches(0.08))
        accent.fill.solid()
        accent.fill.fore_color.rgb = TEAL
        accent.line.fill.background()

        tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.85), Inches(11.6), Inches(1.7))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = "从湿实验痛点到本地闭环 AIDD 工作台"
        p.font.name = FONT_CN
        p.font.size = Pt(36)
        p.font.bold = True
        p.font.color.rgb = WHITE

        p2 = tf.add_paragraph()
        p2.space_before = Pt(14)
        p2.text = "LogD-Guard × REINVENT 4 × AutoDock Vina 端到端分子设计实战报告"
        p2.font.name = FONT_CN
        p2.font.size = Pt(20)
        p2.font.color.rgb = RGBColor(148, 226, 213)

        sb = s1.shapes.add_textbox(Inches(0.8), Inches(3.85), Inches(11.4), Inches(1.0))
        stf = sb.text_frame
        stf.word_wrap = True
        sp = stf.paragraphs[0]
        sp.text = "基于 Loeffler et al. (J. Cheminform. 2024, 16:20) REINVENT 4 架构，将自研 pH 7.4 LogD 随机森林模型、\nPAINS/适用域质检与 3D 靶点分子对接串联为可交互、零数据泄露的本地药物发现闭环。"
        sp.font.name = FONT_CN
        sp.font.size = Pt(14.5)
        sp.font.color.rgb = RGBColor(203, 213, 225)
        sp.line_spacing = 1.35

        # 底部 4 个核心数字徽章
        badges = [
            ("4,200", "AstraZeneca 实测 pH 7.4 LogD 训练库"),
            ("17.7M / CPU", "本地部署 REINVENT 4.9.34 生成引擎"),
            ("68.8% / 40.6%", "De Novo & Mol2Mol 目标 LogD 命中率"),
            ("-8.587 kcal/mol", "COX-2 (4PH9) 候选分子最优对接亲和力"),
        ]
        for idx, (val, lbl) in enumerate(badges):
            x = 0.8 + idx * 2.95
            box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(5.45), Inches(2.75), Inches(1.15))
            box.adjustments[0] = 0.08
            box.fill.solid()
            box.fill.fore_color.rgb = RGBColor(23, 55, 94)
            box.line.color.rgb = TEAL
            box.line.width = Pt(1)
            btf = box.text_frame
            btf.word_wrap = True
            bp1 = btf.paragraphs[0]
            bp1.alignment = PP_ALIGN.CENTER
            bp1.text = val
            bp1.font.name = FONT_CN
            bp1.font.size = Pt(18)
            bp1.font.bold = True
            bp1.font.color.rgb = WHITE
            bp2 = btf.add_paragraph()
            bp2.alignment = PP_ALIGN.CENTER
            bp2.space_before = Pt(4)
            bp2.text = lbl
            bp2.font.name = FONT_CN
            bp2.font.size = Pt(10)
            bp2.font.color.rgb = RGBColor(186, 230, 253)

        # ==========================================================
        # Slide 2: Why LogD & Why cLogP Fails
        # ==========================================================
        s2 = prs.slides.add_slide(blank)
        set_slide_bg(s2, LIGHT_BG)
        add_header(
            s2,
            "1. 故事起点：为什么早期筛选需要专门的 pH 7.4 LogD 模型？",
            "传统 cLogP 忽略生理条件下的电离效应，在可电离药物分子上产生系统性偏差",
            2,
        )

        add_card(s2, 0.6, 1.25, 5.5, 5.55, accent_top=BLUE)
        add_card_title(s2, 0.85, 1.42, 5.0, "湿实验痛点与数据基线", BLUE)
        add_bullets(s2, 0.85, 1.9, 5.0, 4.7, [
            ("LogP vs. LogD (pH 7.4)", "cLogP 仅衡量中性分子的脂水分配；而在生理 pH 7.4 下，大量酸、碱、两性离子会发生质子化/去质子化，真实决定膜通透性与溶解度的是 LogD。"),
            ("实证偏差（4,200 化合物）", "在 ChEMBL3301361 (AstraZeneca) 实测库上，RDKit cLogP 直接预测 pH 7.4 LogD 的误差在可电离分子上急剧放大（Top 偏差可达 3+ 对数单位）。"),
            ("典型湿实验反例", "以布洛芬（Ibuprofen）为例：cLogP ≈ 3.07 看似偏脂溶，但 pH 7.4 下羧酸去质子化为 -COO⁻，实测 LogD 仅 ~0.51！"),
            ("项目目标", "构建一个懂电离特征、能给出置信度、且能直接驱动 AI 生成模型的专属 LogD-Guard。"),
        ], font_size=13, space_after=10)

        add_card(s2, 6.35, 1.25, 6.35, 5.55, accent_top=TEAL)
        add_card_title(s2, 6.6, 1.42, 5.9, "电离偏差误差分析（Day 2 实测图）", TEAL)
        add_image_fit(s2, os.path.join(BASE_DIR, "outputs", "day2_ionization_bias.png"), 6.55, 1.88, 5.95, 4.75)

        # ==========================================================
        # Slide 3: LogD-Guard Model & Validation
        # ==========================================================
        s3 = prs.slides.add_slide(blank)
        set_slide_bg(s3, LIGHT_BG)
        add_header(
            s3,
            "2. 自研模型底座：LogD-Guard 的特征工程与防虚高验证",
            "混合特征随机森林（150 Trees）+ Scaffold Split 骨架划分 + 双重不确定度量化",
            3,
        )

        # 上方 3 个 KPI
        add_kpi_box(s3, 0.6, 1.22, 2.85, 1.05, "2,056 维", "2048 Morgan + 8 理化/电离特征", BLUE)
        add_kpi_box(s3, 3.65, 1.22, 2.85, 1.05, "R² = 0.600", "Scaffold Split 严苛泛化 (RMSE 0.761)", TEAL)
        add_kpi_box(s3, 6.7, 1.22, 2.85, 1.05, "AD + Std", "训练集 Tanimoto 适用域 + 树间方差", AMBER)
        add_kpi_box(s3, 9.75, 1.22, 2.95, 1.05, "100% 离线", "本地毫秒级推理，零配方泄露风险", GREEN)

        add_card(s3, 0.6, 2.45, 6.0, 4.38, accent_top=BLUE)
        add_card_title(s3, 0.85, 2.6, 5.5, "Random Split vs. Scaffold Split（防数据泄露）", BLUE)
        add_image_fit(s3, os.path.join(BASE_DIR, "outputs", "day3_random_vs_scaffold_split.png"), 0.8, 3.02, 5.6, 3.65)

        add_card(s3, 6.8, 2.45, 5.9, 4.38, accent_top=TEAL)
        add_card_title(s3, 7.05, 2.6, 5.4, "混合特征 + 置信度分层（High / Medium / Low）", TEAL)
        add_image_fit(s3, os.path.join(BASE_DIR, "outputs", "day3_v2_hybrid_uncertainty.png"), 7.0, 3.02, 5.5, 3.65)

        # ==========================================================
        # Slide 4: REINVENT 4 Paper Architecture
        # ==========================================================
        s4 = prs.slides.add_slide(blank)
        set_slide_bg(s4, LIGHT_BG)
        add_header(
            s4,
            "3. 理论基石：REINVENT 4 现代生成式分子设计架构",
            "基于 Loeffler et al., Journal of Cheminformatics (2024) 16:20 — 将药物设计重构为逆向设计问题",
            4,
        )

        # 左侧：4 大生成先验模型
        add_card(s4, 0.6, 1.25, 6.1, 5.55, accent_top=NAVY)
        add_card_title(s4, 0.85, 1.42, 5.6, "四大核心生成器（Generators & Priors）", NAVY)
        add_bullets(s4, 0.85, 1.92, 5.6, 4.7, [
            ("Reinvent（无条件 RNN）", "从零生成全新 SMILES，负责 De Novo 化学空间探索。"),
            ("Mol2Mol（条件 Transformer）", "在 >2,000 亿对 PubChem 分子对（ECFP4 相似度 ≥ 0.50 + Ranking Loss）上预训练，把负对数似然直接与结构相似性挂钩，专攻先导物优化与骨架跃迁。"),
            ("LibInvent（R-基团修饰）", "固定核心母核，在指定位点做组合库式的取代基装饰。"),
            ("LinkInvent（Linker 设计）", "连接两个片段/弹头，适用于 PROTAC 与片段生长（Fragment Linking）。"),
        ], font_size=13, space_after=11)

        # 右侧：三大优化引擎 + DAP 公式
        add_card(s4, 6.95, 1.25, 5.75, 5.55, accent_top=TEAL)
        add_card_title(s4, 7.2, 1.42, 5.2, "优化策略与 DAP 强化学习机制", TEAL)
        add_bullets(s4, 7.2, 1.92, 5.25, 2.75, [
            ("三大训练范式", "支持迁移学习（TL，小样本微调）、课程学习（CL，由易到难）以及核心的强化学习（RL / Staged Learning）。"),
            ("DAP 强化学习策略", "同时维护冻结的 Prior（老师）与可更新的 Agent（学生），通过增强似然约束 Agent 不偏离化学合理性："),
        ], font_size=13, space_after=9)

        eq_box = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.25), Inches(4.05), Inches(5.15), Inches(0.78))
        eq_box.adjustments[0] = 0.1
        eq_box.fill.solid()
        eq_box.fill.fore_color.rgb = RGBColor(241, 245, 249)
        eq_box.line.color.rgb = TEAL
        etf = eq_box.text_frame
        ep = etf.paragraphs[0]
        ep.alignment = PP_ALIGN.CENTER
        ep.text = "log P_aug(T) = log P_prior(T) + σ · S(T)"
        ep.font.name = "Consolas"
        ep.font.size = Pt(15)
        ep.font.bold = True
        ep.font.color.rgb = NAVY

        add_bullets(s4, 7.2, 5.02, 5.25, 1.65, [
            ("模块化打分生态", "原生支持 QED、SA Score、CustomAlerts，并可通过 ExternalProcess / DockStream 接入任意自研 QSAR 或 3D 对接引擎。"),
        ], font_size=13, space_after=6)

        # ==========================================================
        # Slide 5: How LogD-Guard Plugs into REINVENT 4 (Mode B)
        # ==========================================================
        s5 = prs.slides.add_slide(blank)
        set_slide_bg(s5, LIGHT_BG)
        add_header(
            s5,
            "4. 架构耦合：如何把 LogD-Guard 变成 REINVENT 4 的“实时罗盘”？",
            "Mode B 闭环机制：LogD-Guard 作为 ExternalProcess 插件，与内置成药性组件共同驱动 RL 进化",
            5,
        )

        # 左侧闭环步骤卡片
        steps_data = [
            ("Step 1 · 采样生成 (Agent)", "REINVENT 4 每轮采样 Batch = 32 个候选 SMILES，通过 stdin 管道传出。", BLUE),
            ("Step 2 · 插件打分 (LogD-Guard)", "reinvent_logd_scorer.py 调用 150 棵随机森林预测 pH 7.4 LogD，输出 JSON。", TEAL),
            ("Step 3 · MPO 奖励合成", "0.40 LogD + 0.25 SA + 0.20 QED + 0.15 CustomAlerts（几何平均）。", AMBER),
            ("Step 4 · DAP 权重更新", "Agent 根据奖励分更新神经网络参数；IdenticalMurckoScaffold 防止骨架重复。", NAVY),
        ]
        for i, (t, d, col) in enumerate(steps_data):
            y = 1.3 + i * 1.35
            add_card(s5, 0.6, y, 6.2, 1.15, border_color=col, accent_top=col)
            add_card_title(s5, 0.85, y + 0.12, 5.7, t, col, size=14)
            tb = s5.shapes.add_textbox(Inches(0.85), Inches(y + 0.52), Inches(5.7), Inches(0.55))
            tf = tb.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = d
            p.font.name = FONT_CN
            p.font.size = Pt(12)
            p.font.color.rgb = DARK_SLATE

        # 右侧 MPO 权重与设计哲学
        add_card(s5, 7.1, 1.3, 5.6, 5.2, accent_top=TEAL)
        add_card_title(s5, 7.35, 1.48, 5.1, "为什么 Mode B 优势显著？", TEAL)
        add_bullets(s5, 7.35, 1.98, 5.1, 4.35, [
            ("环境解耦", "REINVENT 4 跑在 .venv_reinvent（PyTorch CPU），LogD-Guard 跑在 .venv（scikit-learn + RDKit），通过标准 JSON 通信，互不污染依赖。"),
            ("专属判别标准", "REINVENT 4 自带的 QED/SA 不知道项目的 pH 7.4 LogD 目标；LogD-Guard 占 40% 最大权重，用 double_sigmoid 锁定 LogD ∈ [1.0, 3.0]。"),
            ("可扩展的积木架构", "理论上可叠加 N 个插件（如 hERG、CYP、活性预测），配合 Staged Learning 分阶段引导进化。"),
            ("真实项目数据安全", "全流程纯本地运行，核心分子结构与湿实验模型不上传任何第三方云端。"),
        ], font_size=13, space_after=10)

        # ==========================================================
        # Slide 6: Local Engineering & Real-World Pitfalls Solved
        # ==========================================================
        s6 = prs.slides.add_slide(blank)
        set_slide_bg(s6, LIGHT_BG)
        add_header(
            s6,
            "5. 本地落地实录：轻量化 CPU 部署与踩坑排障",
            "在无独立 NVIDIA 显卡的常规办公笔记本（i7-1365U / 32 GB RAM）上打通全链路",
            6,
        )

        add_card(s6, 0.6, 1.3, 5.7, 5.4, accent_top=NAVY)
        add_card_title(s6, 0.85, 1.48, 5.2, "硬件评估与环境隔离方案", NAVY)
        add_bullets(s6, 0.85, 1.98, 5.2, 4.5, [
            ("硬件实测", "Intel Core i7-1365U（10 核 12 线程）、32 GB 内存、Intel Iris Xe 核显（无 CUDA），C 盘余量 ~100 GB。"),
            ("算力结论", "本地不做从头预训练，只做中小型 RL 推理（Batch 32 × 10–20 轮），CPU 版 PyTorch 完全胜任（单次 RL 仅 1–2 分钟）。"),
            ("双环境隔离", ".venv_reinvent 安装 REINVENT 4.9.34（PyTorch 2.13 CPU）+ Zenodo 预训练 Prior；.venv 承载 LogD-Guard、Streamlit 与 Meeko。"),
            ("对接引擎免编译方案", "避开 pip install vina 在 Windows 缺二进制包的坑，直接采用官方单文件 vina_1.2.7_win.exe + Meeko 0.8.0。"),
        ], font_size=13, space_after=10)

        add_card(s6, 6.55, 1.3, 6.15, 5.4, accent_top=AMBER)
        add_card_title(s6, 6.8, 1.48, 5.65, "实测解决的 4 个 Windows / REINVENT 4.9.34 关键问题", AMBER)
        add_bullets(s6, 6.8, 1.98, 5.65, 4.5, [
            ("1. shlex.split 反斜杠吞没", "REINVENT4 的 ExternalProcess 用 POSIX 模式解析 args，Windows 反斜杠会被转义丢失；统一改为正斜杠路径（C:/.../reinvent_logd_scorer.py）后解决。"),
            ("2. ExternalProcess 协议字段", "endpoint.params 必须显式声明 property = \"predictions\"，与评分脚本 stdout JSON 字段严格对齐。"),
            ("3. TOML 版本语法升级", "REINVENT 4.9.34 移除 [parameters].unique_sequences，且 [[stage]] 强制要求 min_steps < max_steps。"),
            ("4. 缺失隐式依赖补全", "core 安装漏掉了画图模块所需的 scipy，Meeko 0.8.0 需要 gemmi，均已定位并补齐。"),
        ], font_size=13, space_after=10)

        # ==========================================================
        # Slide 7: Experiment 1 — De Novo Mode B Results
        # ==========================================================
        s7 = prs.slides.add_slide(blank)
        set_slide_bg(s7, LIGHT_BG)
        add_header(
            s7,
            "6. 实战一：De Novo 从头生成（Mode B 20 轮强化学习）",
            "使用 reinvent_pubchem.prior，从零探索满足 LogD ∈ [1.0, 3.0] 的全新类药空间",
            7,
        )

        add_kpi_box(s7, 0.6, 1.22, 2.9, 1.05, "640 / 98.0%", "20 轮生成 SMILES / 有效率", BLUE)
        add_kpi_box(s7, 3.7, 1.22, 2.9, 1.05, "68.75%", "Step 18 目标 LogD 命中率峰值", TEAL)
        add_kpi_box(s7, 6.8, 1.22, 2.9, 1.05, "0.631", "Step 18 批次平均 MPO 得分", AMBER)
        add_kpi_box(s7, 9.9, 1.22, 2.8, 1.05, "0.981", "Top 1 分子 MPO 综合分", GREEN)

        add_card(s7, 0.6, 2.48, 7.1, 4.35, accent_top=NAVY)
        add_card_title(s7, 0.85, 2.65, 6.6, "强化学习收敛趋势与生成特征分析", NAVY)
        add_bullets(s7, 0.85, 3.12, 6.6, 3.55, [
            ("配置概要", "reinvent4_modeB_demo.toml：20 轮 × 32 分子/轮，目标锁定 LogD 1.0–3.0（权重 0.40）+ SA（0.25）+ QED（0.20）+ PAINS（0.15）。"),
            ("学习效果显著", "Agent 迅速学会避开极端亲水/疏水区，第 18 轮批次平均分攀升至 0.631，近七成（68.75%）生成分子精准落入理想 LogD 区间。"),
            ("高质量新骨架涌现", "Top 1 分子不仅 pH 7.4 LogD 落在黄金中点（1.99），同时具备极佳的合成可行性（SA = 2.18）与类药性（QED = 0.930）。"),
            ("定位总结", "De Novo 适合项目早期“无明确先导物时”开拓全新专利化学空间（IP Expansion）。"),
        ], font_size=13, space_after=10)

        add_card(s7, 7.95, 2.48, 4.75, 4.35, accent_top=GREEN)
        add_card_title(s7, 8.2, 2.65, 4.3, "De Novo Top 1 代表分子", GREEN)
        add_image_fit(s7, mol_imgs["denovo_top"], 8.25, 3.1, 4.15, 2.2)
        add_bullets(s7, 8.2, 5.4, 4.25, 1.3, [
            ("MPO 综合分", "0.9812"),
            ("Pred_LogD (pH 7.4)", "1.99（目标 1.0–3.0）"),
            ("SA / QED", "SA = 2.18 | QED = 0.930"),
        ], font_size=12, space_after=4)

        # ==========================================================
        # Slide 8: Experiment 2 — Mol2Mol Lead Optimization
        # ==========================================================
        s8 = prs.slides.add_slide(blank)
        set_slide_bg(s8, LIGHT_BG)
        add_header(
            s8,
            "7. 实战二：Mol2Mol 先导物优化（布洛芬 → COX-2 衍生物）",
            "以 (S)-Ibuprofen（LogD = 0.51）为起点，10 轮 RL 将目标 LogD 命中率从 15.6% 拉升至 40.6%",
            8,
        )

        # 左侧：种子 vs 优化对比
        add_card(s8, 0.6, 1.25, 4.0, 5.55, accent_top=AMBER)
        add_card_title(s8, 0.85, 1.42, 3.5, "起点：种子分子 (S)-Ibuprofen", AMBER)
        add_image_fit(s8, mol_imgs["ibuprofen"], 0.9, 1.9, 3.4, 2.0)
        add_bullets(s8, 0.85, 4.05, 3.5, 2.55, [
            ("痛点", "pH 7.4 羧酸完全电离，LogD 仅 0.51（偏低，低于 1.0–3.0 理想区）。"),
            ("实验设置", "10 轮 RL × 32 分子 = 320 个衍生分子（282 个有效），distance_threshold = 100 允许适度骨架跃迁。"),
            ("命中率跃升", "目标 LogD 命中率从 Step 1 的 15.6% 提升至 Step 10 的 40.6%，Top MPO 达 0.951。"),
        ], font_size=12.5, space_after=8)

        # 右侧：3 个药化启发发现
        add_card(s8, 4.85, 1.25, 7.85, 5.55, accent_top=TEAL)
        add_card_title(s8, 5.1, 1.42, 7.3, "RL 自动学到的经典药化优化策略（Top 典型案例）", TEAL)

        cases = [
            ("REINVENT_Top3（生物电子等排体替换）", mol_imgs["top3"], "将 -COOH 替换为 -CONH₂，消除负电荷，LogD 从 0.51 精准拉升至 2.43（MPO = 0.948）。"),
            ("REINVENT_Top4（联苯丙酸骨架跃迁）", mol_imgs["top4"], "在邻位引入氯代苯环形成联苯丙酸结构，高度神似强效 NSAID 药物氟比洛芬（LogD = 2.11）。"),
            ("REINVENT_Top6（疏水通道延伸）", mol_imgs["top6"], "保留关键羧酸药效团，同时延伸出第二个苯环 + 羟基（LogD = 1.33），兼顾极性与疏水匹配。"),
        ]
        for idx, (ctitle, cimg, cdesc) in enumerate(cases):
            y = 1.92 + idx * 1.6
            add_image_fit(s8, cimg, 5.05, y, 2.35, 1.42)
            add_card_title(s8, 7.55, y + 0.08, 4.9, ctitle, NAVY, size=13)
            tb = s8.shapes.add_textbox(Inches(7.55), Inches(y + 0.45), Inches(4.9), Inches(0.95))
            tf = tb.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = cdesc
            p.font.name = FONT_CN
            p.font.size = Pt(12)
            p.font.color.rgb = DARK_SLATE
            p.line_spacing = 1.2

        # ==========================================================
        # Slide 9: Why Mode A After Mode B?
        # ==========================================================
        s9 = prs.slides.add_slide(blank)
        set_slide_bg(s9, LIGHT_BG)
        add_header(
            s9,
            "8. 为什么 Mode B 之后还要做一次 Mode A 质检？",
            "Mode B 追求“快”，只看树均值；Mode A 充当“防作弊质检员”，拦下盲区分子与反应性伪阳性",
            9,
        )

        # 对比表格
        rows, cols = 6, 4
        tbl_shape = s9.shapes.add_table(rows, cols, Inches(0.6), Inches(1.3), Inches(12.1), Inches(3.35))
        tbl = tbl_shape.table
        tbl.columns[0].width = Inches(2.5)
        tbl.columns[1].width = Inches(2.3)
        tbl.columns[2].width = Inches(2.3)
        tbl.columns[3].width = Inches(5.0)

        headers = ["评估维度", "Mode B（RL 实时插件）", "Mode A（生成后质检台）", "为什么这一步不可或缺？"]
        for c, h in enumerate(headers):
            style_table_cell(tbl.cell(0, c), h, bold=True, font_size=12, color=WHITE, bg_color=NAVY, align=PP_ALIGN.CENTER if c in (1, 2) else PP_ALIGN.LEFT)

        table_data = [
            ("LogD (150 棵树均值)", "计算", "计算", "作为核心理化目标驱动方向。"),
            ("AD 适用域 (Max_Sim)", "不计算（提速）", "计算", "对比 4,200 个训练集指纹，识别超出模型经验的盲区外推分子。"),
            ("树间方差 (Std / 置信度)", "不计算（提速）", "计算", "防止“一半树猜 0、一半树猜 4，平均凑出 2.0”的伪高分。"),
            ("480+ PAINS & 反应性基团", "仅配 2–4 条基础规则", "完整 PAINS + 酰氯/苄卤", "在实测中成功抓出 Top7(-CH₂Br)、Top9(-COCl)、Top10 氯代烷。"),
            ("规范 SMILES 去重与 TPSA", "按轮次堆叠", "去重 + TPSA/MW 门控", "避免重复分子占坑，挑出真正靠谱的 Top 10 送去跑 3D 对接。"),
        ]
        for r_idx, row_vals in enumerate(table_data, start=1):
            bg = WHITE if r_idx % 2 == 1 else RGBColor(241, 245, 249)
            for c_idx, val in enumerate(row_vals):
                col = DARK_SLATE
                bld = (c_idx == 0)
                if c_idx == 1 and "不计算" in val:
                    col = RED
                elif c_idx == 2:
                    col = GREEN
                    bld = True
                style_table_cell(
                    tbl.cell(r_idx, c_idx), val, bold=bld, font_size=11.5, color=col, bg_color=bg,
                    align=PP_ALIGN.CENTER if c_idx in (1, 2) else PP_ALIGN.LEFT,
                )

        # 底部洞察卡片
        add_card(s9, 0.6, 4.9, 12.1, 1.85, border_color=RED, accent_top=RED)
        add_card_title(s9, 0.85, 5.05, 11.5, "实战案例复盘：RL 的“刷分漏洞（Reward Hacking）”是如何被抓出来的？", RED)
        add_bullets(s9, 0.85, 5.48, 11.5, 1.15, [
            ("现象", "在最初的 Mol2Mol 跑分中，含酰氯（-C(=O)Cl）和苄基溴（-CH₂Br）的分子也拿到了高 MPO 分，因为当时 CustomAlerts 仅写了 2 条示例 SMARTS。"),
            ("闭环改进", "Mode A 质检及时拦截了这些水溶液中不稳定的反应性基团，并促使我们在网页端 Mode B 默认开启酰氯/苄卤 SMARTS 惩罚，从源头堵住漏洞。"),
        ], font_size=12.5, space_after=6)

        # ==========================================================
        # Slide 10: AutoDock Vina 3D Docking Funnel
        # ==========================================================
        s10 = prs.slides.add_slide(blank)
        set_slide_bg(s10, LIGHT_BG)
        add_header(
            s10,
            "9. 结构验证漏斗：AutoDock Vina 3D 靶点分子对接",
            "为什么不在笔记本 CPU 上把 Vina 塞进 RL？算力经济学对比 + COX-2 (4PH9) 实测排行榜",
            10,
        )

        # 左侧：算力经济学对比
        add_card(s10, 0.6, 1.25, 4.55, 5.55, accent_top=BLUE)
        add_card_title(s10, 0.85, 1.42, 4.05, "漏斗式筛选 vs. 实时对接 RL", BLUE)
        add_bullets(s10, 0.85, 1.92, 4.05, 4.65, [
            ("实测速度基准", "单分子 Vina 对接（exhaustiveness = 8）在 i7 笔记本 CPU 上耗时 ~6.9 秒。"),
            ("实时塞入 RL 的代价", "若 32 分子 × 10 轮 = 320 个分子全跑对接，串行需 ~37 分钟；50 轮则需 3–6 小时。"),
            ("漏斗式两步走（性价比最优）", "① REINVENT4 + LogD-Guard 生成仅需 1–2 分钟；② Mode A 挑出 Top 10 Clean 分子；③ Vina 仅对 Top 10 跑对接，2.7 分钟全部出结果！"),
            ("未来扩展性", "dock_vina_batch.py 已模块化，上多核服务器时加一层 JSON 壳即可无缝变成 REINVENT4 Stage 2 插件。"),
        ], font_size=12.5, space_after=9)

        # 右侧：4PH9 对接实测排行表
        add_card(s10, 5.4, 1.25, 7.3, 5.55, accent_top=TEAL)
        add_card_title(s10, 5.65, 1.42, 6.8, "COX-2 (PDB: 4PH9) pH 7.4 对接实测结果（11 分子，161.8s）", TEAL)

        dtbl_shape = s10.shapes.add_table(7, 4, Inches(5.65), Inches(1.92), Inches(6.8), Inches(3.25))
        dtbl = dtbl_shape.table
        dtbl.columns[0].width = Inches(1.85)
        dtbl.columns[1].width = Inches(1.45)
        dtbl.columns[2].width = Inches(1.1)
        dtbl.columns[3].width = Inches(2.4)
        for c, h in enumerate(["候选分子", "Vina (kcal/mol)", "LogD", "药化评估"]):
            style_table_cell(dtbl.cell(0, c), h, bold=True, font_size=11, color=WHITE, bg_color=NAVY, align=PP_ALIGN.CENTER if c in (1, 2) else PP_ALIGN.LEFT)

        dock_rows = [
            ("REINVENT_Top6", "-8.587", "1.33", "疏水通道延伸，强于原药 +1.11"),
            ("REINVENT_Top5", "-8.261", "1.30", "苯乙胺侧链引入，亲和力大增"),
            ("REINVENT_Top4", "-8.226", "2.11", "联苯丙酸骨架（类氟比洛芬）"),
            ("REINVENT_Top1", "-8.086", "1.32", "最高 MPO 综合分 + 强结合"),
            ("REINVENT_Top3", "-7.481", "2.43", "-CONH₂ 等排体，LogD 拉升至 2.43"),
            ("Seed_Ibuprofen", "-7.475", "0.51", "原始对照基线"),
        ]
        for r_idx, rvals in enumerate(dock_rows, start=1):
            bg = RGBColor(236, 253, 245) if r_idx <= 4 else (RGBColor(254, 243, 199) if r_idx == 6 else WHITE)
            for c_idx, val in enumerate(rvals):
                style_table_cell(
                    dtbl.cell(r_idx, c_idx), val, bold=(r_idx == 1 or c_idx == 1), font_size=11,
                    color=TEAL if (c_idx == 1 and r_idx <= 4) else DARK_SLATE, bg_color=bg,
                    align=PP_ALIGN.CENTER if c_idx in (1, 2) else PP_ALIGN.LEFT,
                )

        add_bullets(s10, 5.65, 5.32, 6.8, 1.35, [
            ("核心结论", "多个衍生分子在把 LogD 从 0.51 优化至 1.3–2.4 的同时，预测结合能显著超越布洛芬（-7.475 → -8.587 kcal/mol），所有 3D 构象已保存为 .pdbqt 供 PyMOL 复核。"),
        ], font_size=12, space_after=4)

        # ==========================================================
        # Slide 11: Streamlit Web Workbench
        # ==========================================================
        s11 = prs.slides.add_slide(blank)
        set_slide_bg(s11, LIGHT_BG)
        add_header(
            s11,
            "10. 工程化交付：三步一体化本地网页工作台（app.py）",
            "将命令行脚本封装为非编程人员也能上手的 Streamlit Web UI（http://localhost:8501）",
            11,
        )

        web_cards = [
            ("Tab 1 · Mode B + Mode A 一键串联", BLUE, [
                ("输入参数", "选择 Mol2Mol 或 De Novo、输入先导 SMILES（实时 2D 预览）、设定 RL 轮数与目标 LogD 区间。"),
                ("防呆保护", "默认勾选拦截酰氯/苄卤/过氧化物 SMARTS。"),
                ("一键导出", "自动去重质检，渲染 Top 12 分子 2D 网格图并提供 CSV 下载。"),
            ]),
            ("Tab 2 · AutoDock Vina 靶点对接", TEAL, [
                ("无缝衔接", "自动读取 Step 1 的 Clean Top 分子（可选附带种子对照），或上传自定义 CSV。"),
                ("灵活受体准备", "支持 4 位 PDB ID 自动从 RCSB 下载、上传本地 .pdb 或直接使用 4PH9 示例；支持按共晶配体自动定口袋中心。"),
                ("结果导出", "实时进度条 + Vina/LogD 联合排行表 + 2D 结构卡片 + CSV 下载。"),
            ]),
            ("Tab 3 & 4 · 独立打分与批量筛选", AMBER, [
                ("快速单点评估", "支持手动粘贴多行 SMILES 实时计算 LogD、MPO 与置信度。"),
                ("外部文件审计", "支持上传任意外部 CSV（包括其他模型生成的结果）执行完整 Mode A 体检。"),
                ("开源共享", "完整源码与依赖已整理为 GitHub-ready 精简包，一键同步团队复现。"),
            ]),
        ]
        for idx, (ctitle, ccol, citems) in enumerate(web_cards):
            x = 0.6 + idx * 4.1
            add_card(s11, x, 1.35, 3.9, 5.4, border_color=ccol, accent_top=ccol)
            add_card_title(s11, x + 0.2, 1.55, 3.5, ctitle, ccol, size=14)
            add_bullets(s11, x + 0.2, 2.08, 3.5, 4.45, citems, font_size=12.5, space_after=10)

        # ==========================================================
        # Slide 12: Summary & Next Steps
        # ==========================================================
        s12 = prs.slides.add_slide(blank)
        set_slide_bg(s12, LIGHT_BG)
        add_header(
            s12,
            "11. 总结与下一步规划：从本地验证走向真实项目管线",
            "闭环已通、数据可信、代码可复用——下一步如何继续放大这套工作流的价值？",
            12,
        )

        add_card(s12, 0.6, 1.3, 5.9, 5.4, accent_top=TEAL)
        add_card_title(s12, 0.85, 1.48, 5.4, "本次全流程核心收获", TEAL)
        add_bullets(s12, 0.85, 1.98, 5.4, 4.5, [
            ("打通“数据 → 模型 → 生成 → 对接”闭环", "LogD-Guard 不再是孤立的算分工具，而是真正驱动 REINVENT 4 定向进化的核心插件。"),
            ("兼顾生成创新与质检严谨性", "De Novo（0.981 MPO）与 Mol2Mol（0.951 MPO）生成高效，Mode A + Vina 漏斗成功筛出优于原药的 COX-2 候选分子（-8.587 kcal/mol）。"),
            ("低门槛可复现", "全部跑通在普通 Windows 笔记本 CPU 上，并通过 Streamlit 网页实现零代码交互操作。"),
        ], font_size=13, space_after=12)

        add_card(s12, 6.75, 1.3, 5.95, 5.4, accent_top=NAVY)
        add_card_title(s12, 7.0, 1.48, 5.45, "下一步演进路线（Roadmap）", NAVY)
        add_bullets(s12, 7.0, 1.98, 5.45, 4.5, [
            ("1. 扩充多插件 MPO 矩阵", "按项目需求叠加 hERG、水溶性（LogS）或靶点活性 QSAR 插件，并引入 Staged Learning 两阶段优化。"),
            ("2. 3D 相互作用指纹与 AI 重打分", "在 Vina 输出的 .pdbqt 基础上，用 PyMOL 核验关键氢键（如 COX-2 Tyr385 / Arg120），或引入 GNINA 3D-CNN 重打分。"),
            ("3. 湿实验闭环反馈（Active Learning）", "挑选 Top 候选分子进行合成与实测，将真实 pH 7.4 LogD 与 IC₅₀ 数据反哺回训练集，持续迭代模型精度。"),
        ], font_size=13, space_after=12)

        os.makedirs(os.path.dirname(OUT_PPTX), exist_ok=True)
        prs.save(OUT_PPTX)
        print(f"Saved PPTX: {OUT_PPTX}")


if __name__ == "__main__":
    main()
