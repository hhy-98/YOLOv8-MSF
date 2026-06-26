import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics.nn.modules.conv import Conv

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False


def apply_ultralytics_conv(image_path, conv_layer):
    """
    使用 Ultralytics Conv 层处理红外图像
    """
    # 加载图片 - 红外图像通常为灰度图
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # 修改1: 直接以灰度模式读取
    if image is None:
        raise ValueError(f"无法加载图片: {image_path}")

    # 红外图像预处理：归一化并转换为三通道以适应Conv层
    image_normalized = image.astype(np.float32) / 255.0

    # 将单通道红外图像转换为三通道（重复三个相同通道）
    image_3channel = np.stack([image_normalized] * 3, axis=-1)

    # 转换维度以适应 PyTorch (H, W, C) -> (C, H, W)
    image_tensor = torch.from_numpy(image_3channel.transpose(2, 0, 1)).float()
    image_tensor = image_tensor.unsqueeze(0)  # 添加batch维度

    # 使用 Conv 层处理
    with torch.no_grad():
        result_tensor = conv_layer(image_tensor)

    # 转换回 numpy 格式
    result = result_tensor.squeeze(0).numpy().transpose(1, 2, 0)

    # 对于红外图像，通常只显示第一个通道或转换为灰度
    result_gray = result[:, :, 0]  # 取第一个通道
    result_display = np.clip(result_gray * 255, 0, 255).astype(np.uint8)

    return image, result_display


# 使用示例
if __name__ == "__main__":
    your_image_path = "D:\\Myloading\\PaperAndCode\\code\\ultralytics-8.3.145\\runs\\detect\\predict\\0_60_30_0_01614.jpg"

    # 创建更适合红外图像的 Conv 层
    # 修改2: 使用更适合特征提取的配置
    your_conv_layer = Conv(1, 1, k=3, s=1, p=1)  # 输出通道改为1，更适合红外灰度特征

    try:
        original, processed = apply_ultralytics_conv(your_image_path, your_conv_layer)

        # 显示结果 - 使用灰度色彩映射
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(original, cmap='gray')  # 修改3: 使用灰度色彩映射
        plt.title('原始红外图像')
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.imshow(processed, cmap='gray')  # 修改4: 使用灰度色彩映射
        plt.title('Conv层处理结果')
        plt.axis('off')

        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"处理出错: {e}")