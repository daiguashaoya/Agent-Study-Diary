import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def setup_logger(
    log_file: Path | None = None, level: int = logging.INFO
) -> logging.Logger:
    logger = logging.getLogger("DatasetCleaner")
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s|%(levelname)-7s|%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    # 给句柄设置格式用的方法是setFormatter
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


@dataclass
class CleanerConfig:
    required_fields: list[str] = field(default_factory=lambda: ["prompt", "response"])
    min_text_length: int = 2
    drop_extra_fields: bool = False


@dataclass
class CleanStats:
    total_lines: int = 0
    valid_records: int = 0
    json_decode_errors: int = 0
    invalid_schema_errors: int = 0

    def summary(self) -> str:
        dropped = self.total_lines - self.valid_records
        # 多行输入的时候有括号了，字符串之间不用加逗号
        return (
            f"总行数: {self.total_lines}\n"
            f"保留数: {self.valid_records}\n"
            f"丢弃数: {dropped}\n"
            f"json解析失败数: {self.json_decode_errors}\n"
            f"字段异常数:{self.invalid_schema_errors}\n"
        )


class BaseProcessor:
    def __init__(
        self, input_path: str | Path, output_path: str | Path, logger: logging.Logger
    ):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.logger = logger

    def run(self) -> Any:
        raise NotImplementedError("子类必须实现该方法\n")


class DatasetCleaner(BaseProcessor):
    def __init__(self, config: CleanerConfig, **kwargs: Any):
        super().__init__(**kwargs)
        self.config = config
        self.stats = CleanStats()

    # 判定解析出的record是否有所有required_field、类型是否正确、长度是否合规，并且根据drop_extra_fields整理
    def _validate_and_format(self, record: Any, line_num: int) -> dict[str, Any] | None:
        if not isinstance(record, dict):
            # logger写入日志自带换行
            self.logger.warning(f"第 {line_num} 行不是json对象")
            return None
        cleaned: dict[str, Any] = {}

        for key in self.config.required_fields:
            if key not in record:
                self.logger.warning(f"第 {line_num} 行有误，缺少 {key} 字段")
                return None
            value = record[key]
            if not isinstance(value, str):
                self.logger.warning(
                    f"第 {line_num} 行有误，期待值是 str,但是实际是 {type(value).__name__}"
                )
                return None
            text = value.strip()
            if len(text) < self.config.min_text_length:
                self.logger.warning(
                    f"第 {line_num} 行有误，长度不足，最小是{self.config.min_text_length},实际是{len(text)}"
                )
                return None
            cleaned[key] = text

        if not self.config.drop_extra_fields:
            for key, val in record.items():
                if key not in cleaned:
                    cleaned[key] = val

        return cleaned

    def run(self) -> CleanStats:
        if not self.input_path.is_file():
            self.logger.error("输入路径不存在")
            raise FileNotFoundError("输入路径不存在\n")
        if self.input_path.resolve() == self.output_path.resolve():
            raise ValueError("输入与输出不能指向同一文件")
        self.stats = CleanStats()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"输入路径 ： {self.input_path}")
        self.logger.info(f"输出路径 ： {self.output_path}")
        self.logger.info(f"当前config ： {self.config}")
        # with 能同时多次open
        with (
            open(file=self.input_path, mode="r", encoding="utf-8") as fin,
            open(file=self.output_path, mode="w", encoding="utf-8") as fout,
        ):
            # enumerate可以用start确定起始值，第一个值是index
            for line_num, line in enumerate(fin, start=1):
                line = line.strip()
                if not line:
                    continue
                self.stats.total_lines += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as e:
                    self.stats.json_decode_errors += 1
                    self.logger.warning(f"第 {line_num} 行json解析错误，信息是{e.msg}")
                    continue

                cleaned_record = self._validate_and_format(record, line_num)
                if cleaned_record is None:
                    self.stats.invalid_schema_errors += 1
                    continue

                fout.write(f"{json.dumps(cleaned_record,ensure_ascii=False)}\n")
                self.stats.valid_records += 1
        self.logger.info(self.stats.summary())
        return self.stats


def parse_args() -> argparse.Namespace:
    parse = argparse.ArgumentParser(description="清洗jsonl数据的脚本")
    # 不同命名用逗号隔开
    parse.add_argument("-i", "--input", required=True)
    parse.add_argument("-o", "--output", required=True)
    parse.add_argument("--required-fields", nargs="+", default=["prompt", "response"])
    parse.add_argument("--min-len", type=int, default=2)
    parse.add_argument("--drop-extra", action="store_true")
    parse.add_argument("--log-file", type=str, default=None)

    return parse.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logger = setup_logger(Path(args.log_file) if args.log_file else None)
    config = CleanerConfig(
        required_fields=args.required_fields,
        min_text_length=args.min_len,
        drop_extra_fields=args.drop_extra,
    )
    cleaner = DatasetCleaner(
        config=config, input_path=args.input, output_path=args.output, logger=logger
    )
    cleaner.run()
