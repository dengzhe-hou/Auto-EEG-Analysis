"""Use the single thread assigned by the one-CPU recipe jobs."""

from contextlib import contextmanager


@contextmanager
def use_one_onnx_thread():
    import onnxruntime

    factory = onnxruntime.InferenceSession

    def allocated(path, **kwargs):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        return factory(path, sess_options=options, **kwargs)

    onnxruntime.InferenceSession = allocated
    try:
        yield
    finally:
        onnxruntime.InferenceSession = factory
