"""The activation sink's writer and reader. No engine or GPU: rows are made here."""

import threading

import pytest
import torch

from nnsight.modeling.vllm.sink import SinkWriter, finished_requests, read_request

TIMEOUT = 10


@pytest.fixture
def gate(monkeypatch):
    """Holds the writer thread at its next write until set, standing in for a slow disk."""
    gate = threading.Event()
    write = SinkWriter._write

    def held(self, *args):
        assert gate.wait(TIMEOUT)
        write(self, *args)

    monkeypatch.setattr(SinkWriter, "_write", held)
    yield gate
    gate.set()


def in_thread(fn):
    """Run ``fn`` on a thread; return the thread and the list its exception lands in."""
    errors = []

    def run():
        try:
            fn()
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, errors


class TestRoundTrip:
    def test_steps_join_in_order_with_their_positions(self, tmp_path):
        prompt, first, second = torch.randn(6, 4), torch.randn(1, 4), torch.randn(1, 4)
        writer = SinkWriter(tmp_path)
        writer.put("r", "layer16", prompt, range(6))
        writer.put("r", "layer16", first, [6])
        writer.put("r", "layer16", second, [7])
        writer.finish("r")
        writer.close()

        rows, positions = read_request(tmp_path, "r")["layer16"]
        assert torch.equal(rows, torch.cat([prompt, first, second]))
        assert positions.tolist() == list(range(8))

    def test_interleaved_requests_and_keys_stay_apart(self, tmp_path):
        writer = SinkWriter(tmp_path)
        for step in range(3):
            for r in range(4):
                for k in range(2):
                    writer.put(f"r{r}", f"k{k}", torch.full((1, 2), 100 * r + 10 * k + step), [step])
        for r in range(4):
            writer.finish(f"r{r}")
        writer.close()

        assert list(finished_requests(tmp_path)) == ["r0", "r1", "r2", "r3"]
        for r in range(4):
            found = read_request(tmp_path, f"r{r}")
            assert set(found) == {"k0", "k1"}
            for k in range(2):
                assert found[f"k{k}"][0][:, 0].tolist() == [100 * r + 10 * k + step for step in range(3)]

    @pytest.mark.parametrize(
        "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64, torch.int64, torch.bool]
    )
    def test_dtype_survives(self, tmp_path, dtype):
        rows = torch.tensor([[0, 1], [3, 0]]).to(dtype)
        writer = SinkWriter(tmp_path)
        writer.put("r", "k", rows, [0, 1])
        writer.finish("r")
        writer.close()
        read, _ = read_request(tmp_path, "r")["k"]
        assert read.dtype == dtype
        assert torch.equal(read, rows)

    @pytest.mark.parametrize("shape", [(3,), (3, 2, 4), (0, 4)])
    def test_row_shape_survives(self, tmp_path, shape):
        rows = torch.randn(shape)
        writer = SinkWriter(tmp_path)
        writer.put("r", "k", rows, range(shape[0]))
        writer.finish("r")
        writer.close()
        assert torch.equal(read_request(tmp_path, "r")["k"][0], rows)

    def test_non_contiguous_rows(self, tmp_path):
        rows = torch.randn(4, 3).t()
        writer = SinkWriter(tmp_path)
        writer.put("r", "k", rows, range(3))
        writer.finish("r")
        writer.close()
        assert torch.equal(read_request(tmp_path, "r")["k"][0], rows)

    def test_rows_that_require_grad(self, tmp_path):
        rows = torch.randn(2, 3, requires_grad=True)
        writer = SinkWriter(tmp_path)
        writer.put("r", "k", rows, range(2))
        writer.finish("r")
        writer.close()
        assert torch.equal(read_request(tmp_path, "r")["k"][0], rows)

    def test_rows_are_copied_before_put_returns(self, tmp_path, gate):
        rows = torch.ones(2, 3)
        writer = SinkWriter(tmp_path)
        writer.put("r", "k", rows, range(2))
        rows.zero_()
        gate.set()
        writer.finish("r")
        writer.close()
        assert torch.equal(read_request(tmp_path, "r")["k"][0], torch.ones(2, 3))

    @pytest.mark.parametrize("request_id", ["../escape", "a/b", "..", "chat:é 1", "100%2F"])
    def test_any_request_id_stays_in_the_directory(self, tmp_path, request_id):
        directory = tmp_path / "sink"
        writer = SinkWriter(directory)
        writer.put(request_id, "k", torch.ones(1), [0])
        writer.finish(request_id)
        writer.close()
        assert list(finished_requests(directory)) == [request_id]
        assert read_request(directory, request_id)["k"][0].tolist() == [1]
        assert [path.name for path in tmp_path.iterdir()] == ["sink"]


class TestPublishing:
    def test_unfinished_request_stays_partial(self, tmp_path):
        writer = SinkWriter(tmp_path)
        writer.put("done", "k", torch.ones(1), [0])
        writer.put("cut", "k", torch.ones(1), [0])
        writer.finish("done")
        writer.close()
        assert list(finished_requests(tmp_path)) == ["done"]
        assert (tmp_path / "cut.acts.partial").exists()
        with pytest.raises(FileNotFoundError):
            read_request(tmp_path, "cut")

    def test_finish_without_rows_leaves_no_file(self, tmp_path):
        writer = SinkWriter(tmp_path)
        writer.finish("r")
        writer.close()
        assert list(tmp_path.iterdir()) == []

    def test_reused_request_id_replaces_the_file(self, tmp_path):
        writer = SinkWriter(tmp_path)
        for value in (1.0, 2.0):
            writer.put("r", "k", torch.tensor([value]), [0])
            writer.finish("r")
        writer.close()
        assert read_request(tmp_path, "r")["k"][0].tolist() == [2.0]

    @pytest.mark.parametrize("kept", [3, 20, -1])
    def test_truncated_file_raises(self, tmp_path, kept):
        writer = SinkWriter(tmp_path)
        writer.put("r", "k", torch.ones(4), range(4))
        writer.finish("r")
        writer.close()
        path = tmp_path / "r.acts"
        path.write_bytes(path.read_bytes()[:kept])
        with pytest.raises(ValueError, match="middle of a record"):
            read_request(tmp_path, "r")


class TestBackpressure:
    # Each record below is one float32 row and one int64 position: 12 bytes.

    def test_put_blocks_while_full_and_resumes(self, tmp_path, gate):
        writer = SinkWriter(tmp_path, max_pending_bytes=24)
        writer.put("r", "k", torch.ones(1), [0])
        writer.put("r", "k", torch.ones(1), [1])
        thread, errors = in_thread(lambda: writer.put("r", "k", torch.ones(1), [2]))
        thread.join(0.2)
        assert thread.is_alive()

        gate.set()
        thread.join(TIMEOUT)
        assert not thread.is_alive() and not errors
        writer.finish("r")
        writer.close()
        assert read_request(tmp_path, "r")["k"][1].tolist() == [0, 1, 2]

    def test_record_larger_than_the_bound_goes_through(self, tmp_path):
        writer = SinkWriter(tmp_path, max_pending_bytes=1)
        thread, errors = in_thread(
            lambda: [writer.put("r", "k", torch.ones(100), range(100)) for _ in range(3)]
        )
        thread.join(TIMEOUT)
        assert not thread.is_alive() and not errors
        writer.finish("r")
        writer.close()
        assert len(read_request(tmp_path, "r")["k"][0]) == 300

    def test_finish_does_not_wait_on_a_full_queue(self, tmp_path, gate):
        writer = SinkWriter(tmp_path, max_pending_bytes=12)
        writer.put("r", "k", torch.ones(1), [0])
        thread, errors = in_thread(lambda: writer.finish("r"))
        thread.join(TIMEOUT)
        assert not thread.is_alive() and not errors
        gate.set()
        writer.close()
        assert list(finished_requests(tmp_path)) == ["r"]


class TestFailure:
    @pytest.fixture
    def full_disk(self, monkeypatch, gate):
        """Every write fails once ``gate`` opens."""

        def fail(self, *args):
            assert gate.wait(TIMEOUT)
            raise OSError("No space left on device")

        monkeypatch.setattr(SinkWriter, "_write", fail)

    def test_blocked_put_is_released_with_the_error(self, tmp_path, gate, full_disk):
        writer = SinkWriter(tmp_path, max_pending_bytes=12)
        writer.put("r", "k", torch.ones(1), [0])
        thread, errors = in_thread(lambda: writer.put("r", "k", torch.ones(1), [1]))
        thread.join(0.2)
        assert thread.is_alive()

        gate.set()
        thread.join(TIMEOUT)
        assert not thread.is_alive()
        assert isinstance(errors[0].__cause__, OSError)

    def test_finish_stays_quiet_and_close_raises(self, tmp_path, gate, full_disk):
        writer = SinkWriter(tmp_path)
        writer.put("r", "k", torch.ones(1), [0])
        gate.set()
        writer._thread.join(TIMEOUT)
        writer.finish("r")
        with pytest.raises(RuntimeError, match="failed to write"):
            writer.put("r", "k", torch.ones(1), [1])
        with pytest.raises(RuntimeError, match="failed to write"):
            writer.close()
        assert list(finished_requests(tmp_path)) == []

    def test_put_after_close_raises(self, tmp_path):
        writer = SinkWriter(tmp_path)
        writer.close()
        writer.close()
        with pytest.raises(RuntimeError, match="closed"):
            writer.put("r", "k", torch.ones(1), [0])


class TestRefusals:
    @pytest.fixture
    def writer(self, tmp_path):
        writer = SinkWriter(tmp_path)
        yield writer
        writer.close()

    @pytest.mark.parametrize("rows", [torch.ones(3, 2), torch.tensor(1.0)])
    def test_rows_without_a_position_each(self, writer, rows):
        with pytest.raises(ValueError, match="one position per row"):
            writer.put("r", "k", rows, [0])

    @pytest.mark.parametrize("rows", [torch.ones(1, 3), torch.ones(1, 2, dtype=torch.float64)])
    def test_rows_that_cannot_join_the_earlier_ones(self, writer, rows):
        writer.put("r", "k", torch.ones(1, 2), [0])
        with pytest.raises(ValueError, match="earlier rows"):
            writer.put("r", "k", rows, [1])

    def test_request_id_too_long_for_a_file_name(self, writer):
        with pytest.raises(ValueError, match="too long"):
            writer.put("r" * 250, "k", torch.ones(1), [0])

    def test_bound_must_be_positive(self, tmp_path):
        with pytest.raises(ValueError, match="positive"):
            SinkWriter(tmp_path, max_pending_bytes=0)
