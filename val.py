import cv2
import torch
from ultralytics import YOLO
import time
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


class YOLOv8RealtimeValidator:
    def __init__(self, model_path='best.pt', conf_thres=0.5, iou_thres=0.45):
        """
        初始化YOLOv8实时验证器

        参数:
            model_path: 模型路径 (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt)
            conf_thres: 置信度阈值
            iou_thres: IOU阈值
        """
        # 加载模型
        self.model = YOLO(model_path)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        # 检查是否有GPU
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"使用设备: {self.device}")
        print(f"模型类别数: {len(self.model.names)}")
        print(f"类别名称: {list(self.model.names.values())}")

        # 颜色映射用于不同类别
        self.colors = self._generate_colors(len(self.model.names))

        # FPS计算
        self.fps_history = []

    def _generate_colors(self, num_classes):
        """为每个类别生成随机颜色"""
        np.random.seed(42)
        colors = []
        for i in range(num_classes):
            color = tuple(map(int, np.random.randint(50, 255, 3)))
            colors.append(color)
        return colors

    def predict_frame(self, frame):
        """
        对单帧图像进行预测

        返回:
            annotated_frame: 标注后的帧
            results_dict: 检测结果字典
        """
        # 推理
        results = self.model(frame, conf=self.conf_thres, iou=self.iou_thres, verbose=False)

        # 获取标注后的帧
        annotated_frame = results[0].plot()

        # 提取检测信息
        result_data = []
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()

                result_data.append({
                    'class': self.model.names[cls_id],
                    'confidence': conf,
                    'bbox': xyxy  # [x1, y1, x2, y2]
                })

        return annotated_frame, result_data

    def calculate_fps(self, start_time):
        """计算FPS"""
        fps = 1 / (time.time() - start_time)
        self.fps_history.append(fps)
        if len(self.fps_history) > 30:  # 保留最近30帧的FPS
            self.fps_history.pop(0)
        return np.mean(self.fps_history)

    def run_camera(self, camera_id=0, show_fps=True, show_info=True):
        """
        从摄像头实时检测

        参数:
            camera_id: 摄像头ID (默认0为内置摄像头)
            show_fps: 是否显示FPS
            show_info: 是否显示检测信息
        """
        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            print(f"无法打开摄像头 {camera_id}")
            return

        print("=" * 50)
        print("摄像头实时检测已启动")
        print("按 'q' 键退出")
        print("按 's' 键保存当前帧")
        print("=" * 50)

        while True:
            ret, frame = cap.read()
            if not ret:
                print("无法读取帧")
                break

            start_time = time.time()

            # 预测
            annotated_frame, results = self.predict_frame(frame)

            # 计算FPS
            if show_fps:
                fps = self.calculate_fps(start_time)
                cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 显示检测信息
            if show_info and results:
                info_text = f"检测到 {len(results)} 个目标"
                cv2.putText(annotated_frame, info_text, (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # 显示前3个检测到的目标
                for i, r in enumerate(results[:3]):
                    text = f"{r['class']}: {r['confidence']:.2f}"
                    y_pos = 110 + i * 30
                    cv2.putText(annotated_frame, text, (10, y_pos),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            # 显示结果
            cv2.imshow('YOLOv8 Realtime Detection', annotated_frame)

            # 键盘控制
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"detection_{int(time.time())}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"已保存: {filename}")

        cap.release()
        cv2.destroyAllWindows()
        print("摄像头检测已关闭")

    def run_video(self, video_path, output_path=None, show_fps=True):
        """
        处理视频文件

        参数:
            video_path: 视频文件路径
            output_path: 输出视频路径 (可选)
            show_fps: 是否显示FPS
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"无法打开视频: {video_path}")
            return

        # 获取视频属性
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        print(f"视频尺寸: {width}x{height}, FPS: {fps}")

        # 设置输出视频
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print("=" * 50)
        print("视频检测已启动")
        print("按 'q' 键退出")
        print("=" * 50)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            start_time = time.time()

            # 预测
            annotated_frame, results = self.predict_frame(frame)

            # 计算并显示FPS
            current_fps = self.calculate_fps(start_time)
            if show_fps:
                cv2.putText(annotated_frame, f"FPS: {current_fps:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 显示进度
            progress = (frame_count / total_frames) * 100
            cv2.putText(annotated_frame, f"Progress: {progress:.1f}%",
                        (width - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 写入输出视频
            if writer:
                writer.write(annotated_frame)

            # 显示
            cv2.imshow('YOLOv8 Video Detection', annotated_frame)

            frame_count += 1

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        print(f"处理完成! 共处理 {frame_count} 帧")

    def run_image_folder(self, folder_path, output_folder=None, show_preview=True):
        """
        批量处理图片文件夹

        参数:
            folder_path: 图片文件夹路径
            output_folder: 输出文件夹路径 (可选)
            show_preview: 是否显示预览 (使用matplotlib)
        """
        folder = Path(folder_path)
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']

        images = [f for f in folder.iterdir()
                  if f.suffix.lower() in image_extensions]

        if not images:
            print(f"在 {folder_path} 中未找到图片")
            return

        # 按文件名排序
        images.sort(key=lambda x: x.name)

        print(f"=" * 50)
        print(f"找到 {len(images)} 张图片")
        print(f"输出文件夹: {output_folder if output_folder else '不保存'}")
        print(f"显示预览: {'是' if show_preview else '否'}")
        print("=" * 50)

        if output_folder:
            output_path = Path(output_folder)
            output_path.mkdir(parents=True, exist_ok=True)

        for idx, img_path in enumerate(images):
            frame = cv2.imread(str(img_path))
            if frame is None:
                print(f"⚠ 无法读取图片: {img_path.name}")
                continue

            # 预测
            annotated_frame, results = self.predict_frame(frame)

            # 保存结果
            if output_folder:
                save_path = output_path / f"detected_{img_path.name}"
                cv2.imwrite(str(save_path), annotated_frame)

            # 显示结果
            if show_preview:
                try:
                    # 转换为RGB格式用于matplotlib显示
                    annotated_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

                    # 使用matplotlib显示
                    fig, ax = plt.subplots(1, figsize=(14, 10))
                    ax.imshow(annotated_rgb)
                    ax.set_title(f"[{idx + 1}/{len(images)}] {img_path.name}\n检测到 {len(results)} 个目标",
                                 fontsize=12)
                    ax.axis('off')
                    plt.tight_layout()
                    plt.show(block=False)  # 非阻塞显示
                    plt.pause(0.5)  # 显示0.5秒
                    plt.close(fig)
                except Exception as e:
                    print(f"⚠ 预览显示失败: {e}")
                    print("  继续处理下一张图片...")

            print(f"✓ 处理完成 [{idx + 1}/{len(images)}]: {img_path.name}, 检测到 {len(results)} 个目标")

        print("=" * 50)
        print("所有图片处理完成!")
        if output_folder:
            print(f"结果已保存到: {output_folder}")
        print("=" * 50)


def main():
    """主函数 - 演示各种用法"""

    print("=" * 50)
    print("YOLOv8 实时验证器")
    print("=" * 50)

    # 创建验证器
    model_name = input("输入模型名称 (默认 yolov8n.pt): ").strip()
    if not model_name:
        model_name = 'yolov8n.pt'

    conf = input("输入置信度阈值 (默认 0.5): ").strip()
    conf = float(conf) if conf else 0.5

    validator = YOLOv8RealtimeValidator(
        model_path=model_name,
        conf_thres=conf,
        iou_thres=0.45
    )

    print("\n选择运行模式:")
    print("1. 摄像头实时检测")
    print("2. 视频文件检测")
    print("3. 图片文件夹批量检测")

    choice = input("\n请输入选项 (1/2/3): ").strip()

    if choice == '1':
        camera_id = input("输入摄像头ID (默认0): ").strip()
        camera_id = int(camera_id) if camera_id else 0
        validator.run_camera(camera_id=camera_id)

    elif choice == '2':
        video_path = input("输入视频路径: ").strip()
        if not video_path:
            print("请提供视频路径")
            return
        output_path = input("输出视频路径 (可选, 直接回车跳过): ").strip()
        output_path = output_path if output_path else None
        validator.run_video(video_path, output_path)

    elif choice == '3':
        folder_path = input("输入图片文件夹路径: ").strip()
        if not folder_path:
            print("请提供图片文件夹路径")
            return
        output_folder = input("输出文件夹路径 (可选, 直接回车跳过): ").strip()
        output_folder = output_folder if output_folder else None

        # 询问是否显示预览
        show_preview = input("是否显示预览? (y/n, 默认y): ").strip().lower()
        show_preview = show_preview != 'n'

        validator.run_image_folder(folder_path, output_folder, show_preview)

    else:
        print("无效选项, 运行默认摄像头模式")
        validator.run_camera()


if __name__ == "__main__":
    main()