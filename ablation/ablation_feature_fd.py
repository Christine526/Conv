import os
from PIL import Image, ImageDraw, ImageFont

ROOT = "/home/zhouzhiyan-uestc/workspace/Conv/ablation"
FOLDERS = [f"featviz_{i}" for i in range(1, 6)]
LAYER_IDX = 0                     # 选 4=tail.conv（推荐），或 3=body.block1.conv
OUT = f"ablation_panel_layer{LAYER_IDX}.png"
COL_LABELS = ["S1","S2","S3","S4","S5"]  # 换成你的消融名

imgs_feat, imgs_spec = [], []
for d in FOLDERS:
    p = os.path.join(ROOT, d, f"test_layer{LAYER_IDX}_DSRC.png")
    img = Image.open(p).convert("RGBA")
    w, h = img.size
    imgs_feat.append(img.crop((0, 0, w//2, h)))
    imgs_spec.append(img.crop((w//2, 0, w, h)))

gap = 8
col_w = max(im.width for im in imgs_feat)
col_h = max(im.height for im in imgs_feat)
W = len(FOLDERS)*col_w + (len(FOLDERS)-1)*gap
H = 2*col_h + gap
canvas = Image.new("RGBA", (W, H), (255,255,255,255))

# 上排：空间
x = 0
for im in imgs_feat:
    canvas.paste(im, (x, 0)); x += col_w + gap
# 下排：频谱
x = 0
for im in imgs_spec:
    canvas.paste(im, (x, col_h + gap)); x += col_w + gap

draw = ImageDraw.Draw(canvas)
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
except: font = None

# 列标题
for i, lab in enumerate(COL_LABELS):
    tw, th = draw.textsize(lab, font=font)
    cx = i*(col_w+gap) + col_w//2
    draw.text((cx - tw//2, 8), lab, fill=(0,0,0), font=font)

# 行标题
for r, txt in enumerate(["Spatial feature", "Log-spectrum"]):
    draw.text((4, r*(col_h+gap)+8), txt, fill=(0,0,0), font=font)

canvas.save(OUT)
print("saved to", OUT)
