from PIL import Image
import os
from transformers import CLIPProcessor, CLIPModel
import torch

# 加载模型和处理器
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)

# 类别标签
text = ['back_pack', 'bike', 'calculator', 'headphones', 'keyboard',
        'laptop_computer', 'monitor', 'mouse', 'mug', 'projector']

# 图片文件夹路径
image_folder = r'C:\Users\Lenovo\Desktop\sjtu\Prp\office_caltech_10\amazon'

# 支持的图片格式
image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff'}

# 遍历文件夹及子文件夹
for root, dirs, files in os.walk(image_folder):
    for file in files:
        # 检查文件扩展名
        if os.path.splitext(file)[1].lower() in image_extensions:
            image_path = os.path.join(root, file)

            try:
                # 打开图片
                image = Image.open(image_path).convert('RGB')

                # 处理输入
                inputs = processor(text=text, images=image, return_tensors="pt", padding=True)

                # 预测
                with torch.no_grad():
                    outputs = model(**inputs)
                    logits_per_image = outputs.logits_per_image
                    probs = logits_per_image.softmax(dim=1)

                # 获取预测结果
                predicted_idx = probs.argmax().item()
                predicted_class = text[predicted_idx]
                confidence = probs[0][predicted_idx].item()

                # 打印结果
                print(f"\n文件: {os.path.relpath(image_path, image_folder)}")
                print(f"预测类别: {predicted_class}")
                print(f"置信度: {confidence:.4f}")

                # 可选：打印所有类别的概率
                print("所有类别概率:")
                for i in range(len(text)):
                    print(f"  {text[i]}: {probs[0][i].item():.4f}")

            except Exception as e:
                print(f"\n处理图片 {file} 时出错: {str(e)}")

print("\n处理完成!")