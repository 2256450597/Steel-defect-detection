import argparse
import torch
from ultralytics import YOLO

# 默认配置（跨平台兼容）
DEFAULT_MODEL = './ultralytics/cfg/models/v8/yolov8_ResBlock_CBAM_GhostConv.yaml'
DEFAULT_DATA = 'NEU-DET/data.yaml'
DEFAULT_DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def parse_args():
    parse = argparse.ArgumentParser(
        description='钢材缺陷检测 — 改进YOLOv8 训练脚本'
    )
    parse.add_argument(
        '--model', type=str, default=DEFAULT_MODEL,
        help=f'模型配置文件路径 (默认: {DEFAULT_MODEL})'
    )
    parse.add_argument(
        '--data_dir', type=str, default=DEFAULT_DATA,
        help=f'数据集 yaml 路径 (默认: {DEFAULT_DATA})'
    )
    parse.add_argument(
        '--device', type=str, default=DEFAULT_DEVICE,
        help=f'推理设备 (默认: {DEFAULT_DEVICE})'
    )
    parse.add_argument('--epochs', type=int, default=100, help='训练轮数 (默认: 100)')
    parse.add_argument('--batch', type=int, default=4, help='批次大小 (默认: 4)')
    parse.add_argument('--workers', type=int, default=2, help='数据加载线程数 (默认: 2)')
    args = parse.parse_args()
    return args


def main():
    args = parse_args()
    print(f"设备: {args.device}")
    print(f"模型: {args.model}")
    print(f"数据: {args.data_dir}")
    model = YOLO(args.model)
    model.train(
        data=args.data_dir,
        device=args.device,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        amp=False,
    )


if __name__ == '__main__':
    main()
