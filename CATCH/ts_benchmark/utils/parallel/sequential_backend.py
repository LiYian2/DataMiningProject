# -*- coding: utf-8 -*-

from __future__ import absolute_import

import os
import warnings
from typing import Tuple, Any, NoReturn, Callable, Optional, List, Dict

from ts_benchmark.utils.parallel.base import TaskResult, SharedStorage


class SequentialResult(TaskResult):

    def __init__(self):
        self._result = None

    def result(self) -> Any:
        return self._result

    def put(self, value: Any) -> NoReturn:
        self._result = value


class SequentialSharedStorage(SharedStorage):

    def __init__(self):
        self.storage = {}

    def put(self, name: str, value: Any) -> NoReturn:
        self.storage[name] = value

    def get(self, name: str, default_value: Any = None) -> Any:
        return self.storage.get(name, default_value)


class SequentialBackend:

    def __init__(self, gpu_devices: Optional[List[int]] = None, **kwargs):
        super().__init__()
        self.gpu_devices = gpu_devices if gpu_devices is not None else []
        self.storage = None

    def init(self) -> NoReturn:
        self.storage = SequentialSharedStorage()
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        if os.environ.get("SLURM_JOB_ID") and visible_devices is not None:
            # --gpus uses indices within the GPUs allocated by Slurm.
            allocated_devices = visible_devices.split(",") if visible_devices else []
            if any(index < 0 or index >= len(allocated_devices) for index in self.gpu_devices):
                raise ValueError("Requested GPU index is outside the Slurm allocation")
            selected_devices = [allocated_devices[index] for index in self.gpu_devices]
        else:
            selected_devices = list(map(str, self.gpu_devices))
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(selected_devices)

    def schedule(self, fn: Callable, args: Tuple, timeout: float = -1) -> SequentialResult:
        if timeout != -1:
            warnings.warn("timeout is not supported by SequentialBackend, ignoring")
        res = SequentialResult()
        res.put(fn(*args))
        return res

    def close(self, force: bool = False):
        pass

    @property
    def shared_storage(self) -> SharedStorage:
        return self.storage

    @property
    def env(self) -> Dict:
        return {
            "storage": self.shared_storage,
        }

    def execute_on_workers(self, func: Callable) -> NoReturn:
        func(self.env)

    def add_worker_initializer(self, func: Callable) -> NoReturn:
        pass
