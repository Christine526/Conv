import os
from PIL import Image, ImageDraw, ImageFont

ROOT = "/home/zhouzhiyan-uestc/workspace/Conv/ablation"
FOLDERS = [f"featviz_{i}" for i in range(1, 6)]   # S1..S5
LAYER_IDX = 4
IN_NAME  = "146_input.png"
GT_NAME  = "146_gt.png"
OUT = f"panel_originalsize_aligned_layer{LAYER_IDX}.png"

# —— 可调参数 ——
gap = 2                  # 行/列间距（像素，越小越紧）
FOOTER_H = 28            # 底部标签高度
CROP_TOP_FRAC = 0.15     # 裁掉特征/频谱拼图上方 test 文本带的比例
CROP_BOTTOM_FRAC = 0.08  # 裁掉下方文本带的比例

def load_rgba(p): 
    return Image.open(p).convert("RGBA")

def crop_text_bands(img, top_frac=CROP_TOP_FRAC, bottom_frac=CROP_BOTTOM_FRAC):
    """裁掉特征/频谱拼图的上下文字带"""
    w, h = img.size
    top = int(h * top_frac)
    bot = int(h * (1 - bottom_frac))
    if bot <= top + 1:  # 极端保护
        top, bot = 0, h
    return img.crop((0, top, w, bot))

# 读取
ins = load_rgba(os.path.join(ROOT, IN_NAME))
gts = load_rgba(os.path.join(ROOT, GT_NAME))

outs, feats, specs = [], [], []
for d in FOLDERS:
    outs.append(load_rgba(os.path.join(ROOT, d, "146.png")))
    raw = load_rgba(os.path.join(ROOT, d, f"test_layer{LAYER_IDX}_DSRC.png"))
    raw = crop_text_bands(raw)
    w, h = raw.size
    feats.append(raw.crop((0,    0, w//2, h)))  # 左：空间特征
    specs.append(raw.crop((w//2, 0, w,    h)))  # 右：频谱

# —— 按列自适应列宽（每列取该列三行中最大宽度） ——
# 列顺序：0=Input, 1..5=S1..S5, 6=GT
col_w = [0]*7
col_h_row1 = [0]*7  # 行1：输出
col_h_row2 = [0]*7  # 行2：特征
col_h_row3 = [0]*7  # 行3：频谱

# 列0：Input
col_w[0] = ins.width
col_h_row1[0] = ins.height

# 列1..5：S1..S5
for i in range(5):
    j = i + 1
    col_w[j] = max(outs[i].width, feats[i].width, specs[i].width)
    col_h_row1[j] = outs[i].height
    col_h_row2[j] = feats[i].height
    col_h_row3[j] = specs[i].height

# 列6：GT
col_w[6] = gts.width
col_h_row1[6] = gts.height

# 每行使用该行的最大高度（不缩放）
tile_out_h  = max(col_h_row1)
tile_feat_h = max(col_h_row2)
tile_spec_h = max(col_h_row3)

# 画布大小
W = sum(col_w) + gap*(len(col_w)-1)
H = tile_out_h + gap + tile_feat_h + gap + tile_spec_h + FOOTER_H
canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))

# —— 粘贴：全部采用“左对齐到列起点”，保证三行严格列对齐 ——
# 行1：输出
x = 0
canvas.paste(ins, (x, 0))                 # col0
x += col_w[0] + gap
for i in range(5):                        # col1..col5
    canvas.paste(outs[i], (x, 0))
    x += col_w[i+1] + gap
canvas.paste(gts, (x, 0))                 # col6（注意：这里是 x，不再减 gap）

# 行2：特征（col0/col6 留空，但要占位）
y1 = tile_out_h + gap
x = 0
x += col_w[0] + gap                       # 跳过 col0 占位
for i in range(5):                        # col1..col5
    canvas.paste(feats[i], (x, y1))
    x += col_w[i+1] + gap
# x 现在正好位于 col6 起点，col6 没有特征图，留空即可

# 行3：频谱
y2 = y1 + tile_feat_h + gap
x = 0
x += col_w[0] + gap
for i in range(5):
    canvas.paste(specs[i], (x, y2))
    x += col_w[i+1] + gap
# col6 频谱同样留空

# —— 底部列标签（按每列中心居中绘制） ——
draw = ImageDraw.Draw(canvas)
try:
    font_footer = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
except:
    font_footer = None

labels = ["(a) Input","(b) w/ FB","(c) w/ HL","(d) w/ Rep-Conv","(e) w/o Rep-Conv","(f) DSRC","(g) GT"]
baseline_y = y2 + tile_spec_h

cx = 0
for j, lab in enumerate(labels):
    col_center = cx + col_w[j] // 2
    tw, th = draw.textsize(lab, font=font_footer)
    draw.text((col_center - tw//2, baseline_y + (FOOTER_H - th)//2),
              lab, fill=(0,0,0), font=font_footer)
    cx += col_w[j] + gap

canvas.save(OUT)
print("saved to", OUT)
