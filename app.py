import gradio as gr
import torch
from PIL import Image
from ultralytics import YOLO
import matplotlib.pyplot as plt
import io
import os
import tempfile
from datetime import datetime
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

# 自动检测设备（优先 CUDA，否则 CPU）
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"使用设备: {DEVICE}")

model = YOLO('detect-best.pt')

def predict(img, conf, iou):
    results = model.predict(img, conf=conf, iou=iou, device=DEVICE)
    cls = results[0].boxes.cls

    counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    for i in cls:
        counts[int(i)] = counts.get(int(i), 0) + 1

    fig, ax = plt.subplots()
    categories = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled_inscale', 'scratches']
    values = [counts[c] for c in range(6)]
    ax.bar(categories, values)
    ax.set_title('Category-Count')
    plt.ylim(0, 5)
    plt.xticks(rotation=45, ha="right")
    ax.set_xlabel('Category')
    ax.set_ylabel('Count')
    buf = io.BytesIO()
    FigureCanvas(fig).print_png(buf)
    plt.close(fig)
    chart_img = Image.open(buf)

    for r in results:
        im_bgr = r.plot()
        detect_img = Image.fromarray(im_bgr[..., ::-1])

    # 保存到临时文件用于下载
    tmp_dir = tempfile.mkdtemp()
    detect_path = os.path.join(tmp_dir, "detect_result.png")
    chart_path = os.path.join(tmp_dir, "chart_result.png")
    detect_img.save(detect_path)
    chart_img.save(chart_path)

    return detect_img, chart_img, detect_path, chart_path


base_conf, base_iou = 0.25, 0.45
title = "基于改进YOLOv8算法的工业瑕疵辅助检测系统"

with gr.Blocks(title=title) as demo:
    gr.Markdown(f"# {title}")
    gr.Markdown("上传图片即可检测缺陷，可通过滑块调整置信度阈值和 IoU 阈值")

    with gr.Row():
        with gr.Column(scale=2):
            img_input = gr.Image(type="pil", label="上传图片")
            with gr.Row():
                conf_slider = gr.Slider(0, 1, value=base_conf, label="置信度阈值 (Confidence)")
                iou_slider = gr.Slider(0, 1, value=base_iou, label="IoU 阈值")
            predict_btn = gr.Button("开始检测", variant="primary")

        with gr.Column(scale=3):
            with gr.Row():
                detect_output = gr.Image(type="pil", label="检测结果")
                chart_output = gr.Image(type="pil", label="缺陷类别统计")

    with gr.Row():
        detect_download = gr.File(label="下载检测结果")
        chart_download = gr.File(label="下载柱状图")

    gr.Examples(
        examples=[["example1.jpg", base_conf, base_iou],
                  ["example2.jpg", base_conf, base_iou],
                  ["example3.jpg", base_conf, base_iou]],
        inputs=[img_input, conf_slider, iou_slider]
    )

    predict_btn.click(
        predict,
        [img_input, conf_slider, iou_slider],
        [detect_output, chart_output, detect_download, chart_download]
    )

demo.launch(css="footer {display: none !important;}")
