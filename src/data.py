"""
/src/data.py
"""

import numpy as np

NUM_ALLOW_CHAR: list[str] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "A", "B", "C", "D", "E", "F"]
NUM_ALLOW_CHAR_SET: set[str] = set(NUM_ALLOW_CHAR)
MAX_LEN: int = 16


class NumberString:
    def __init__(self, num_str: str) -> None:
        self.num_str = num_str
        if not self.verify():
            raise ValueError(f"Invalid number: {num_str}")

    def get_str(self):
        return self.num_str

    def verify(self) -> bool:
        return set(self.num_str).issubset(NUM_ALLOW_CHAR_SET)

    @staticmethod
    def decimal(num: int):
        return NumberString(str(num))


class BaseNumber:
    def __init__(self, decimal_num: int, base: int):
        self.decimal_num: int = decimal_num
        self.base: int = base
        self.num_str: NumberString = self.convert_base(decimal_num, target_base=base)
        self.str_len: int = len(self.get_str())

    @staticmethod
    def convert_base(num: int, *, target_base: int) -> NumberString:
        if target_base > len(NUM_ALLOW_CHAR) or target_base < 0:
            raise ValueError("Invalid base")
        if num == 0:
            return NumberString(NUM_ALLOW_CHAR[0])

        res: str = ""
        while num > 0:
            res += NUM_ALLOW_CHAR[num % target_base]
            num //= target_base
        return NumberString(res)

    def change_base(self, target_base: int):
        self.base = target_base
        self.num_str = self.convert_base(self.decimal_num, target_base=target_base)

    def get_str(self) -> str:
        return self.num_str.get_str()

    def get_str_len(self) -> int:
        return self.str_len

    def __add__(self, other):
        if isinstance(other, BaseNumber):
            return BaseNumber(self.decimal_num + other.decimal_num, base=self.base)
        return NotImplemented

    def __sub__(self, other):
        if isinstance(other, BaseNumber):
            return BaseNumber(self.decimal_num - other.decimal_num, base=self.base)
        return NotImplemented

    def __str__(self):
        return self.get_str()[::-1]

def build_dataset_numpy(begin: int, end: int) -> tuple[np.ndarray, np.ndarray]:
    if begin > end or begin < 0:
        raise ValueError("Invalid begin")

    nums = np.arange(begin, end)
    N = len(nums)

    # 直接创建一个形状为 (N, 4) 的全 0 矩阵，类型为 float32
    y = np.zeros((N, 4), dtype=np.float32)

    mod3 = (nums % 3 == 0)
    mod5 = (nums % 5 == 0)

    # 使用布尔索引，在对应的列写入 1.0，直接形成 One-Hot 编码
    y[~mod3 & ~mod5, 0] = 1.0  # 对应 "1000"
    y[ mod3 & ~mod5, 1] = 1.0  # 对应 "0100"
    y[~mod3 &  mod5, 2] = 1.0  # 对应 "0010"
    y[ mod3 &  mod5, 3] = 1.0  # 对应 "0001"

    # 将二进制字符串按位拆分成列表，转为形状为 (N, 16) 的 float32 矩阵
    x = np.array([list(f"{i:016b}"[::-1]) for i in nums], dtype=np.float32)

    return x, y


def split_dataset(
        x: np.ndarray,
        y: np.ndarray,
        test_ratio: float = 0.2,
        shuffle: bool = True
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    自动划分训练集和测试集
    :return: ((x_train, y_train), (x_test, y_test))
    """
    if not (0 < test_ratio < 1):
        raise ValueError("test_ratio 必须在 0 到 1 之间")

    # 为了保持 x 和 y 一一对应，我们通过“打乱索引”来实现乱序
    indices = np.arange(len(x))
    if shuffle:
        np.random.shuffle(indices)

    # 计算分割点
    split_index = int(len(x) * (1 - test_ratio))

    # 划分索引
    train_indices, test_indices = indices[:split_index], indices[split_index:]

    # 利用划分好的索引提取数据
    return (x[train_indices], y[train_indices]), (x[test_indices], y[test_indices])


def dataset(
        *,
        begin: int,
        end: int,
        test_ratio: float,
        shuffle: bool
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    x, y = build_dataset_numpy(begin=begin, end=end)
    return split_dataset(x, y, test_ratio=test_ratio, shuffle=shuffle)

def main():
    ...

if __name__ == "__main__":
    main()


