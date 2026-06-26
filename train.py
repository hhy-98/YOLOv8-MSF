import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
import os
import time
import cv2

os.environ['YOLO_CONFIG_DIR'] = '.'

if __name__ == '__main__':
    # 你的模型文件
    model = YOLO("ultralytics\cfg\models\yolov8-MSF.yaml") 

    # ===================== 训练（已修复路径错误）=====================
    model.train(
        # 关键：用相对路径！不要用长绝对路径，避免报错
        data='datasets\FLIR\data.yaml',
        cache=False,
        imgsz=640,
        epochs=150,
        batch=16,
        workers=4,
        device=0,
        optimizer='SGD',
        weight_decay=0.0005,
        amp=True,
        pretrained=False,
    )

# # 评估模型在验证集上的性能
# metrics = model.val()
#
# # 对图像执行目标检测
# results = model("path/to/image.jpg")  # 对图像进行预测
# results[0].show()  # 显示结果
#
# # 将模型导出为 ONNX 格式以进行部署
# # path = model.export(format="onnx")  # 返回导出模型的路径


    # print("\n训练完成！开始 图片检测 + 显示 FPS...")

    # # 加载训练好的模型
    # model = YOLO('runs/detect/train8/weights/best.pt')

    # # ===================== 你只需要改这里：填入你的图片路径 =====================
    # img_path = "D:\\RJ\\Mywork\\YOLOv8-LFDF\\YOLOv8-LFDF\\datasets\\hit-uav\\images\\val\\0_60_30_0_01609.jpg"  # 你的图片路径（可以改）
    # img = cv2.imread(img_path)

    # # ---------------- 正确计算 FPS（只算推理时间）----------------
    # # 预热（必须！GPU需要预热）
    # model(img_path, verbose=False)

    # # 正式计时（只算推理时间）
    # N = 10  # 测10次取平均，更准确
    # total_infer = 0
    # for _ in range(N):
    #     t0 = time.time()
    #     model(img_path, verbose=False)
    #     t1 = time.time()
    #     total_infer += (t1 - t0)

    # avg_time = total_infer / N  # 平均耗时
    # real_fps = 1.0 / avg_time   # 真实FPS
    # # ----------------------------------------------------------

    # # 画检测图 + 写FPS
    # results = model(img_path)
    # annotated_img = results[0].plot()
    # cv2.putText(annotated_img, f"FPS: {real_fps:.1f}",
    #             (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
    #             (0, 255, 0), 3)

    # # 保存结果
    # cv2.imwrite("result_fps_correct.jpg", annotated_img)

    # # 控制台输出（和YOLO官方一致）
    # print(f"\n✅ 正确 FPS 计算完成！")
    # print(f"平均单张推理耗时: {avg_time*1000:.1f} ms")
    # print(f"真实 FPS: {real_fps:.1f}")
    # print(f"带FPS的图片已保存为: result_fps_correct.jpg")


