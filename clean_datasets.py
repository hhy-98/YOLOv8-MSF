import os

# -------------------------- 你的数据集路径 --------------------------
dataset_root = r"D:\\RJ\\Mywork\\YOLOv8-LFDF\\YOLOv8-LFDF\\datasets\\hit-uav"
dontcare_class_id = 4  # 要删除的DontCare类别ID
# -------------------------------------------------------------------

def clean_split(split):
    """
    清理一个数据划分（train/val/test）下的标签和图片
    """
    images_dir = os.path.join(dataset_root, f"images/{split}")
    labels_dir = os.path.join(dataset_root, f"labels/{split}")

    if not os.path.exists(labels_dir):
        print(f"⚠️  找不到标签文件夹：{labels_dir}，跳过")
        return

    removed_labels = 0
    removed_images = 0

    for label_file in os.listdir(labels_dir):
        if not label_file.endswith(".txt"):
            continue

        label_path = os.path.join(labels_dir, label_file)
        with open(label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # 过滤掉DontCare类别的行
        new_lines = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            class_id = int(parts[0])
            if class_id != dontcare_class_id:
                new_lines.append(line + "\n")

        # 如果标签被删空了，就删除标签文件和对应的图片
        if len(new_lines) == 0:
            os.remove(label_path)
            removed_labels += 1

            # 找对应的图片文件（支持jpg/png/jpeg）
            base_name = os.path.splitext(label_file)[0]
            for ext in [".jpg", ".png", ".jpeg"]:
                img_path = os.path.join(images_dir, base_name + ext)
                if os.path.exists(img_path):
                    os.remove(img_path)
                    removed_images += 1
                    break
        else:
            # 写回过滤后的标签
            with open(label_path, "w", encoding="utf-8") as f:
                f.writelines(new_lines)

    print(f"✅ {split} 集处理完成：删除 {removed_labels} 个标签文件，{removed_images} 张图片")


if __name__ == "__main__":
    # 处理train/val/test三个划分
    for split in ["train", "val", "test"]:
        clean_split(split)
    print("\n🎉 所有数据清理完成！接下来修改你的data.yaml即可")