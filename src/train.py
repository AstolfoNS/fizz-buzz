"""
/src/train.py
"""
import os
import random
from pathlib import Path
from typing import Any, Literal, Optional

import data

# 解决 TensorFlow 的 C++ 级别警告
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import keras
from keras import layers
import numpy as np

from main import MODEL_PATH


class ModelCreator:
    def __init__(self):
        self.dataset: dict[str, Any] = self.load_data()
        self.model: Optional[keras.Model] = None
        self.model_status: Optional[Literal["built", "compiled", "trained", "saved"]] = None
        self.model_path: Optional[Path] = None

    @staticmethod
    def load_data() -> dict[str, Any]:
        print("[INFO] 读取数据集...")

        # 自动划分数据集 (80% 训练, 20% 测试)
        (x_train, y_train), (x_test, y_test) = data.dataset(begin=10000, end=65535, test_ratio=0.2, shuffle=True)

        print("[INFO] 数据预处理...")
        # 生成数据集
        return {
            "x_train": x_train,
            "y_train": y_train,
            "x_test": x_test,
            "y_test": y_test,
        }

    def get_or_load_model(self, target_path: Optional[Path] = None) -> keras.Model:
        """获取当前内存中的模型，或从硬盘加载模型 (扁平化逻辑)"""
        # 如果用户明确指定了路径且存在，直接加载
        if target_path and os.path.exists(target_path):
            print(f"[INFO] 正在加载文件模型: {target_path}")
            return keras.models.load_model(target_path)

        # 如果内存中已有训练好的模型，直接使用
        if self.model is not None and self.model_status in ["trained", "saved"]:
            print("[INFO] 正在使用内存中已训练的模型...")
            return self.model

        # 如果实例记录了之前保存的路径，从那里加载
        if self.model_path and os.path.exists(self.model_path):
            print(f"[INFO] 正在加载默认路径模型: {self.model_path}")
            return keras.models.load_model(self.model_path)

        raise RuntimeError("[ERROR] 当前没有可用于评估的模型！请先训练或提供有效路径。")

    def build(self):
        print("[INFO] 构建神经网络架构...")
        if self.model_status is not None:
            raise RuntimeError("[ERROR] 当前模型已完成构建，无法重复构建！")

        self.model = keras.Sequential([
            layers.Input(shape=(16,)),
            layers.Dense(1024, activation="relu"),
            layers.Dense(4, activation="softmax"),
        ])

        self.model_status = "built"

    def compile(self) -> None:
        print("[INFO] 编译模型...")
        if self.model_status != "built":
            raise RuntimeError("[ERROR] 当前模型未完成构建！")

        self.model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        self.model_status = "compiled"

    def train(self) -> None:
        print("[INFO] 开始训练...")
        if self.model_status != "compiled":
            raise RuntimeError("[ERROR] 当前模型未完成编译！")

        x_train = self.dataset["x_train"]
        y_train = self.dataset["y_train"]

        self.model.fit(
            x_train, y_train,
            batch_size=20,
            epochs=100,
            validation_split=0.1
        )
        self.model_status = "trained"

    def evaluate(self, *, model_path: Optional[Path] = None, sample_size: int = 3) -> None:
        print("[INFO] 开始评估模型...")
        model = self.get_or_load_model(model_path)

        x_test = self.dataset["x_test"]
        y_test = self.dataset["y_test"]

        # 计算整体准确率
        test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
        print(f"[INFO] 模型最终准确率(测试集): {test_acc * 100:.2f}%")

        actual_size = min(sample_size, len(x_test))
        # 随机抽取不重复的索引
        sample_indices = random.sample(range(len(x_test)), actual_size)

        x_samples = x_test[sample_indices]
        y_samples = y_test[sample_indices]

        # verbose=0 可以防止控制台输出杂乱的进度条
        predictions = np.argmax(model.predict(x_samples, verbose=0), axis=1)

        print("-" * 30)
        for i in range(actual_size):
            print(f"->真实特征: {x_samples[i]} | 真实标签: {y_samples[i]} | 模型预测: {predictions[i]}")
        print("-" * 30)

    def save(self, model_path: Path) -> None:
        print("[INFO] 正在保存权重...")
        if self.model_status != "trained":
            raise RuntimeError("[ERROR] 当前模型未完成训练，无法保存！")

        self.model.save(model_path)
        self.model_path = model_path
        self.model_status = "saved"
        print(f"[INFO] 权重已成功保存在: {model_path}")

    def predict(self, x: np.ndarray, *, model_path: Optional[Path] = None) -> np.ndarray:
            """
            对给定的特征数据进行推理预测
            :param x: 输入的特征矩阵，形状应为 (N, 16) 或单条数据 (16,)
            :param model_path: 模型路径
            :return: 预测的分类索引数组，形状为 (N,)
            """
            model = self.get_or_load_model(model_path)

            # 如果用户只传入了一条一维数据 (16,)，我们自动为其增加一个 Batch 维度变成 (1, 16)
            if x.ndim == 1:
                x = np.expand_dims(x, axis=0)

            # 取出概率最大的类别索引 (0, 1, 2, 3)
            predictions = np.argmax(model.predict(x, verbose=0), axis=1)

            return predictions


def test_input() -> tuple[list[int], np.ndarray]:
    test_numbers: list[int] = []
    while True:
        input_str: str = input("请输入一个数字(终止请输入: END): ")
        if input_str == "END":
            break
        test_numbers.append(int(input_str))
    # 将十进制整数转化为模型需要的 (N, 16) 浮点特征矩阵
    x_custom = np.array([list(f"{num:016b}"[::-1]) for num in test_numbers], dtype=np.float32)
    return test_numbers, x_custom



def main() -> None:
    model = ModelCreator()

    model.build()
    model.compile()
    model.train()
    model.save(MODEL_PATH)

    # 正常的模型评估
    model.evaluate(sample_size=4, model_path=MODEL_PATH)

    print("\n" + "="*40)
    print("[INFO] 开始进行人工抽查测试...")

    test_numbers, x_custom = test_input()
    # 调用你刚写的 predict 方法
    predictions = model.predict(x_custom, model_path=MODEL_PATH)

    # 映射字典：把索引变回人能看懂的文字
    label_map = {
        0: "",                          # 对应 "1000"
        1: "Fizz",                      # 对应 "0100"
        2: "Buzz",                      # 对应 "0010"
        3: "FizzBuzz"                   # 对应 "0001"
    }

    for num, pred_idx in zip(test_numbers, predictions):
        print(f"数字: {num:<6} | mod3: {num % 3 == 0:<6} | mod5: {num % 5 == 0:<6} | 模型预测结果: {label_map[pred_idx]}")
    print("="*40 + "\n")


if __name__ == "__main__":
    main()
