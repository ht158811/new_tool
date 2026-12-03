from __future__ import annotations

import random
import shutil
from collections.abc import Callable
from pathlib import Path

from dataset_manager.application.preprocessing.models import (
    DatasetSplitConfig, ProcessingRecord,
)
from dataset_manager.infrastructure.preprocessing.common import (
    copy_image_exact, relative_output_path,
)


class DatasetSplitEngine:
    """Deterministically split images while preserving their relative hierarchy."""

    @staticmethod
    def assign(
        records: list[ProcessingRecord], config: DatasetSplitConfig
    ) -> list[tuple[str, ProcessingRecord]]:
        ordered = sorted(
            records, key=lambda record: str(Path(record.image_path).resolve()).casefold()
        )
        random.Random(config.random_seed).shuffle(ordered)
        total = len(ordered)
        names = ("train", "val", "test")
        ratios = (
            config.train_ratio, config.validation_ratio, config.test_ratio,
        )
        exact = [total * ratio for ratio in ratios]
        counts = [int(value) for value in exact]
        remaining = total - sum(counts)
        priority = sorted(
            range(3), key=lambda index: (-(exact[index] - counts[index]), index)
        )
        for index in priority[:remaining]:
            counts[index] += 1

        assignments: list[tuple[str, ProcessingRecord]] = []
        offset = 0
        for name, count in zip(names, counts):
            assignments.extend((name, record) for record in ordered[offset:offset + count])
            offset += count
        return assignments

    @staticmethod
    def copy_record(
        split: str,
        record: ProcessingRecord,
        source_root: str,
        output_directory: Path,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> tuple[int, int]:
        if is_cancelled is not None and is_cancelled():
            raise InterruptedError("数据集比例划分任务已取消")
        image_relative = relative_output_path(record.image_path, source_root)
        image_output = output_directory / split / image_relative
        copy_image_exact(record.image_path, image_output)
        annotation_count = 0
        annotation_output: Path | None = None
        try:
            if record.annotation_path and Path(record.annotation_path).is_file():
                annotation_relative = relative_output_path(
                    record.annotation_path, source_root
                )
                annotation_output = output_directory / split / annotation_relative
                annotation_output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(record.annotation_path, annotation_output)
                annotation_count = 1
        except Exception:
            image_output.unlink(missing_ok=True)
            if annotation_output is not None:
                annotation_output.unlink(missing_ok=True)
            raise
        return 1, annotation_count
