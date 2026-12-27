"""Stream activations to disk without making the forward wait on the disk.

A value a block saves stays on the worker until its request ends and then travels
home with the output. That suits an experiment and not a harvest: a long generation
or an every-layer capture grows worker memory for the life of the request, and all
of it crosses to the client at the end. Writing from the block instead makes every
request in the batch wait on the disk at every step.

A **sink** separates the two. The thread that runs the forward copies rows into host
memory and queues them; one writer thread appends them to one open file per request:

.. code-block:: python

    writer = SinkWriter("/data/acts")
    writer.put("req-0", "layer16", rows, positions=range(6))   # the prompt
    writer.put("req-0", "layer16", row, positions=[6])         # a decode step
    writer.finish("req-0")
    writer.close()

    rows, positions = read_request("/data/acts", "req-0")["layer16"]

The queue is bounded in bytes, since a prompt's rows and a decode step's differ in
size by orders of magnitude and a count would bound nothing. When the disk falls
behind, `put` blocks: the engine slows to the disk's pace rather than dropping rows
or growing without limit.

A request's file carries a ``.partial`` suffix until the request finishes and is then
renamed, so a file under its final name is always whole, and a worker that dies
mid-request leaves only a ``.partial`` behind. The rename orders the file against a
crash of the process, not a loss of power: nothing here calls ``fsync``.

A file is a run of *records*, one per `put`: a fixed-size length, a JSON header, the
positions as ``int64``, then the rows' raw bytes. Appending needs no index rewritten
at the end, and raw bytes keep ``bfloat16``, which numpy's format cannot hold.
"""

from __future__ import annotations

import json
import os
import struct
import threading
import time
from collections import deque
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import quote, unquote

import torch

_SUFFIX = ".acts"
_PARTIAL = ".partial"

#: The byte length of a record's JSON header, ahead of the header itself.
_LENGTH = struct.Struct("<Q")

#: The longest file name common filesystems accept, in bytes.
_MAX_NAME = 255

#: Seconds the writer waits after waking, so that it writes a step's rows as one batch.
_LINGER = 0.002


def _file_name(request: str) -> str:
    """The file name ``request`` is stored under; reversible, and always inside the directory.

    A request id can be a client's own string, so a separator in it must not reach
    the path.
    """
    return quote(request, safe="") + _SUFFIX


def _raw(tensor: torch.Tensor) -> memoryview:
    """The bytes of a contiguous CPU tensor, without a copy."""
    return memoryview(tensor.reshape(-1).view(torch.uint8).numpy())


class SinkWriter:
    """Appends each request's rows to a file of its own, from a background thread.

    `put` and `finish` are called by the thread that runs the forward; everything
    that touches the disk happens on the writer thread. A write that fails (a full
    disk, say) stops the sink for good: rows already queued are dropped rather than
    left to block the forward forever, and the error is raised from the next `put`
    and from `close`. Files finished before it stay valid.
    """

    def __init__(self, directory: str | os.PathLike, max_pending_bytes: int = 2**30) -> None:
        """Create ``directory`` if needed and start the writer thread.

        ``max_pending_bytes`` bounds the host memory held by rows not yet written.
        """
        if max_pending_bytes <= 0:
            raise ValueError(f"max_pending_bytes must be positive, got {max_pending_bytes!r}")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_pending_bytes = max_pending_bytes
        # Shared with the writer thread, and only touched under `_changed`.
        # `_pending` counts a record until it is written, not until it is dequeued,
        # so the ones being written are part of the bound.
        self._changed = threading.Condition()
        self._queue: deque[tuple[str, tuple | None, int]] = deque()
        self._pending = 0
        self._closed = False
        self._error: Exception | None = None
        # Each open request's keys, with the dtype and row shape their first `put`
        # fixed. Only the calling thread touches it.
        self._layouts: dict[str, dict[str, tuple]] = {}
        # A daemon, so a sink nobody closed cannot hold the worker process open.
        self._thread = threading.Thread(target=self._run, name="nnsight-sink", daemon=True)
        self._thread.start()

    def put(self, request: str, key: str, rows: torch.Tensor, positions: Sequence[int]) -> None:
        """Queue a copy of ``rows`` under ``key``, blocking while the queue is full.

        ``positions`` is each row's token position in the request, one per row. The
        copy is made before this returns, because a value read in a block is the
        engine's live buffer and is overwritten by the steps that follow.
        """
        if rows.dim() == 0 or len(rows) != len(positions):
            raise ValueError(
                f"put({key!r}) needs one position per row, got {len(positions)} "
                f"for rows of shape {tuple(rows.shape)}"
            )
        # Raised here, where it is one request's error; on the writer thread it
        # would stop the sink for every request.
        if len(_file_name(request) + _PARTIAL) > _MAX_NAME:
            raise ValueError(f"request id is too long for a file name: {request!r}")
        # Rows that cannot be joined would otherwise surface only on reading, after
        # the run that produced them is over.
        layout = (rows.dtype, tuple(rows.shape[1:]))
        expected = self._layouts.get(request, {}).get(key, layout)
        if layout != expected:
            raise ValueError(f"put({key!r}) got rows of {layout}, but earlier rows were {expected}")

        # Checked before the copy as well as after the wait: a stopped sink should
        # not cost a transfer off the device at every step.
        with self._changed:
            self._check()
        copied = rows.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
        where = torch.tensor(positions, dtype=torch.int64)
        size = copied.nbytes + where.nbytes
        with self._changed:
            # A record larger than the whole bound goes through alone, or it would
            # wait forever.
            self._changed.wait_for(
                lambda: self._error is not None
                or self._closed
                or self._pending == 0
                or self._pending + size <= self.max_pending_bytes
            )
            self._check()
            self._queue.append((request, (key, copied, where), size))
            self._pending += size
            self._changed.notify_all()
        self._layouts.setdefault(request, {})[key] = layout

    def finish(self, request: str) -> None:
        """Queue the rename that publishes ``request``'s file; never blocks on the disk or raises.

        It is called as requests leave the batch, outside any one request's block,
        where an error would take down the engine. A request that put nothing has no
        file and is ignored; a request id used again replaces the earlier file.
        """
        if self._layouts.pop(request, None) is None:
            return
        with self._changed:
            if self._closed or self._error is not None:
                return
            self._queue.append((request, None, 0))
            self._changed.notify_all()

    def close(self) -> None:
        """Write everything queued, stop the thread, and raise if any write failed.

        A request never finished keeps its ``.partial`` file.
        """
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        self._thread.join()
        if self._error is not None:
            raise RuntimeError("the activation sink failed to write") from self._error

    def _check(self) -> None:
        """Raise if the sink can take no more rows; called under `_changed`."""
        if self._error is not None:
            raise RuntimeError("the activation sink failed to write") from self._error
        if self._closed:
            raise RuntimeError("the activation sink is closed")

    def _run(self) -> None:
        """Write queued records in order until the sink is closed and the queue is empty."""
        files: dict[str, BinaryIO] = {}
        try:
            while True:
                with self._changed:
                    self._changed.wait_for(lambda: self._queue or self._closed)
                    if not self._queue:
                        return
                # Let the rest of the step's rows arrive, then take them together.
                # Woken for each record, this thread competes with the forward's
                # for the GIL inside every `put`, which for a decode step's small
                # rows costs the forward more than writing them itself would.
                time.sleep(_LINGER)
                with self._changed:
                    taken, self._queue = self._queue, deque()
                size = 0
                while taken:
                    request, record, record_size = taken.popleft()
                    self._write(files, request, record)
                    size += record_size
                # Dropped before its bytes are released, or a waiting `put` would
                # be let in while this record is still in memory.
                record = None
                with self._changed:
                    self._pending -= size
                    self._changed.notify_all()
        except Exception as error:  # noqa: BLE001 — handed to the caller by `_check`
            self._fail(error)
        finally:
            # Closing flushes, so a disk that fills on the last bytes fails here.
            for file in files.values():
                try:
                    file.close()
                except OSError as error:
                    self._fail(error)

    def _fail(self, error: Exception) -> None:
        """Record the first failure, drop what is queued, and wake a blocked `put`."""
        with self._changed:
            self._error = self._error or error
            self._queue.clear()
            self._pending = 0
            self._changed.notify_all()

    def _write(self, files: dict[str, BinaryIO], request: str, record: tuple | None) -> None:
        """Append ``record`` to the request's file, or publish the file when it is ``None``."""
        path = self.directory / _file_name(request)
        partial = path.with_name(path.name + _PARTIAL)
        if record is None:
            files.pop(request).close()
            os.replace(partial, path)
            return
        if request not in files:
            files[request] = open(partial, "wb")
        file = files[request]
        key, rows, positions = record
        header = json.dumps(
            {"key": key, "dtype": str(rows.dtype).removeprefix("torch."), "shape": list(rows.shape)}
        ).encode()
        file.write(_LENGTH.pack(len(header)))
        file.write(header)
        file.write(_raw(positions))
        file.write(_raw(rows))


def _read_exactly(file: BinaryIO, size: int) -> bytearray:
    """The next ``size`` bytes, raising if the file ends first."""
    data = bytearray(size)
    if file.readinto(data) != size:
        raise ValueError(f"{file.name!r} ends in the middle of a record")
    return data


def _read_tensor(file: BinaryIO, dtype: torch.dtype, shape: list[int]) -> torch.Tensor:
    """The next tensor of ``shape``, over memory of its own."""
    tensor = torch.empty(shape, dtype=dtype)
    # `frombuffer` refuses an empty buffer.
    if tensor.numel() == 0:
        return tensor
    return torch.frombuffer(_read_exactly(file, tensor.nbytes), dtype=dtype).reshape(shape)


def read_request(directory: str | os.PathLike, request: str) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """One finished request's ``{key: (rows, positions)}``, rows in the order they were put.

    Tensors rather than numpy arrays, so ``bfloat16`` comes back as it was written.
    """
    found: dict[str, tuple[list, list]] = {}
    with open(Path(directory) / _file_name(request), "rb") as file:
        # Only the end of the file between records is a clean end.
        while file.peek(1):
            (length,) = _LENGTH.unpack(_read_exactly(file, _LENGTH.size))
            header: dict[str, Any] = json.loads(_read_exactly(file, length))
            shape = header["shape"]
            rows, positions = found.setdefault(header["key"], ([], []))
            positions.append(_read_tensor(file, torch.int64, shape[:1]))
            rows.append(_read_tensor(file, getattr(torch, header["dtype"]), shape))
    return {key: (torch.cat(rows), torch.cat(positions)) for key, (rows, positions) in found.items()}


def finished_requests(directory: str | os.PathLike) -> Iterator[str]:
    """The ids of the requests in ``directory`` whose files are whole, sorted by file name."""
    for path in sorted(Path(directory).glob(f"*{_SUFFIX}")):
        yield unquote(path.name.removesuffix(_SUFFIX))
