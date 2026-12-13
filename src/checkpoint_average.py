"""Усреднение локальных FP32-снимков с сохранением разметки SafeTensors."""

from array import array
from contextlib import ExitStack
import json
import math
from struct import Struct
import sys


HEADER_LENGTH = Struct("<Q")
FLOAT = Struct("<f")
ITEM_SIZE = {"F32": 4, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
BLOCK_SIZE = 2**20


def read_exact(file, size):
    data = file.read(size)
    if len(data) != size:
        raise ValueError(f"Неполный тензор в {file.name}")
    return data


def read_layout(file):
    length = read_exact(file, HEADER_LENGTH.size)
    header_size, = HEADER_LENGTH.unpack(length)
    if not 0 < header_size <= 100_000_000:
        raise ValueError(f"Некорректный заголовок {file.name}")
    header = read_exact(file, header_size)
    layout = json.loads(header)
    if layout.pop("__metadata__", {}).get("format") != "pt":
        raise ValueError(f"Ожидался снимок PyTorch: {file.name}")
    offset = 0
    for name, tensor in sorted(layout.items(), key=lambda item: item[1]["data_offsets"]):
        left, right = tensor["data_offsets"]
        dtype, shape = tensor["dtype"], tensor["shape"]
        if (dtype not in ITEM_SIZE or any(type(size) is not int or size < 0 for size in shape)
                or left != offset or right != left + math.prod(shape) * ITEM_SIZE[dtype]):
            raise ValueError(f"Несовместимый dtype, размер или диапазон тензора {name}")
        offset = right
    if file.seek(0, 2) != len(length) + len(header) + offset:
        raise ValueError(f"Размер полезной нагрузки расходится с заголовком: {file.name}")
    return length + header, layout


def float_block(data):
    values = array("f")
    if values.itemsize != FLOAT.size:
        raise ValueError("Для усреднения нужен IEEE-754 FP32")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    if not all(map(math.isfinite, values)):
        raise ValueError("Неконечное значение параметра или буфера")
    return values


def average_block(blocks):
    first, second, third = (float_block(data) for data in blocks)
    if blocks[0] == blocks[1] == blocks[2]:
        return blocks[0]
    partial = array("f", (a + b for a, b in zip(first, second, strict=True)))
    total = array("f", (a + b for a, b in zip(partial, third, strict=True)))
    mean = array("f", (value / 3 for value in total))
    if not all(map(math.isfinite, mean)):
        raise ValueError("Неконечное среднее после FP32-арифметики")
    if sys.byteorder != "little":
        mean.byteswap()
    return mean.tobytes()


def average_files(paths, output, parameters):
    """Использовать проверенный заголовок первого снимка и потоково заменить данные."""
    if len(paths) != 3:
        raise ValueError("Для среднего нужны три снимка")
    with ExitStack() as stack:
        files = [stack.enter_context(path.open("rb")) for path in paths]
        layouts = [read_layout(file) for file in files]
        header, layout = layouts[0]
        if any(other != layout for _, other in layouts[1:]):
            raise ValueError("Ключи, размеры или порядок хранения тензоров расходятся")
        if not parameters <= layout.keys() or any(layout[key]["dtype"] != "F32"
                                                   for key in parameters):
            raise ValueError("Ожидались обучаемые параметры FP32")
        for file, (source_header, _) in zip(files, layouts, strict=True):
            file.seek(len(source_header))
        with output.open("xb") as target:
            target.write(header)
            ordered = sorted(layout.items(), key=lambda item: item[1]["data_offsets"])
            for name, tensor in ordered:
                left, right = tensor["data_offsets"]
                for offset in range(left, right, BLOCK_SIZE):
                    size = min(BLOCK_SIZE, right - offset)
                    blocks = [read_exact(file, size) for file in files]
                    if name in parameters:
                        target.write(average_block(blocks))
                    else:
                        if blocks[0] != blocks[1] or blocks[0] != blocks[2]:
                            raise ValueError(f"Служебный тензор {name} изменился между эпохами")
                        if tensor["dtype"] == "F32":
                            float_block(blocks[0])
                        target.write(blocks[0])
    return layout


def verify_samples(paths, output, names):
    """Независимо проверить скаляры через struct и FP32-округление."""
    with ExitStack() as stack:
        files = [stack.enter_context(path.open("rb")) for path in (*paths, output)]
        layouts = [read_layout(file) for file in files]
        layout = layouts[0][1]
        if any(other != layout for _, other in layouts[1:]):
            raise ValueError("Разметка готового снимка расходится с исходными")
        checked = {}
        for name in names:
            tensor = layout[name]
            if tensor["dtype"] != "F32":
                raise ValueError(f"Ожидается FP32 при скалярной проверке {name}")
            first, last = tensor["data_offsets"]
            size = (last - first) // FLOAT.size
            indices = sorted({0, size // 2, size - 1})
            for index in indices:
                values = []
                for file, (header, _) in zip(files, layouts, strict=True):
                    file.seek(len(header) + first + FLOAT.size * index)
                    values.append(FLOAT.unpack(read_exact(file, FLOAT.size))[0])
                a, b, c, observed = values
                ab, = FLOAT.unpack(FLOAT.pack(a + b))
                abc, = FLOAT.unpack(FLOAT.pack(ab + c))
                expected, = FLOAT.unpack(FLOAT.pack(abc / 3))
                if observed != expected and not a == b == c == observed:
                    raise ValueError(f"Арифметическая проверка не прошла: {name}[{index}]")
            checked[name] = indices
        return checked
