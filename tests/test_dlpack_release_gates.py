"""DLPack 独立 C consumer 与实验构建故障注入门禁。"""
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sysconfig

import pytest
from bbpe_tokenizer import bbpe_rs

pytestmark = pytest.mark.inference


@pytest.fixture(scope='module')
def consumer(tmp_path_factory):
    torch = pytest.importorskip('torch')
    dest = tmp_path_factory.mktemp('dlpack_c') / ('dlpack_consumer' + sysconfig.get_config_var('EXT_SUFFIX'))
    include = Path(torch.__file__).parent / 'include'
    subprocess.run(['cc', '-shared', '-fPIC', '-pthread', '-O2',
                    '-I' + sysconfig.get_paths()['include'], '-I' + str(include),
                    str(Path(__file__).with_name('dlpack_consumer.c')), '-o', str(dest)], check=True)
    spec = importlib.util.spec_from_file_location('dlpack_consumer', dest)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope='module')
def core(tmp_path_factory):
    from test_dlpack import core as factory
    return factory.__wrapped__(tmp_path_factory)


@pytest.mark.parametrize('versioned', [False, True])
@pytest.mark.parametrize('text', ['', 'C ABI 消费与跨线程释放'])
def test_c_abi_and_foreign_thread_release(core, consumer, versioned, text):
    obj = core.encode_ordinary_dlpack(text)
    capsule = obj.__dlpack__(max_version=(1, 0) if versioned else None)
    assert consumer.consume(capsule, versioned) == core.encode_ordinary(text)
    assert obj._release_count() == 1
    del capsule
    assert obj._release_count() == 1


def test_layout(core, consumer):
    if not hasattr(bbpe_rs, '_bench_dlpack_layout'):
        pytest.skip('requires bench-attribution build')
    assert dict(bbpe_rs._bench_dlpack_layout()) == consumer.layout()


@pytest.mark.parametrize('version', [None, (1, 0)])
def test_capsule_allocation_failure_rolls_back(core, version):
    if not hasattr(bbpe_rs, '_bench_dlpack_fault'):
        pytest.skip('requires bench-attribution build')
    obj = core.encode_ordinary_dlpack('rollback')
    bbpe_rs._bench_dlpack_fault(True, False)
    with pytest.raises(MemoryError, match='injected'):
        obj.__dlpack__(max_version=version)
    assert obj._release_count() == 1
    capsule = obj.__dlpack__(max_version=version)
    del capsule
    assert obj._release_count() == 2


@pytest.mark.parametrize('parallel', [False, True])
def test_signal_at_exact_publication_boundary(core, parallel):
    if not hasattr(bbpe_rs, '_bench_dlpack_fault'):
        pytest.skip('requires bench-attribution build')
    class PublicationSignal(Exception):
        pass
    def handler(*_):
        raise PublicationSignal('publication')
    previous = signal.signal(signal.SIGINT, handler)
    try:
        bbpe_rs._bench_dlpack_fault(False, True)
        method = core.encode_ordinary_parallel_dlpack if parallel else core.encode_ordinary_dlpack
        with pytest.raises(PublicationSignal, match='publication'):
            method('complete before publication')
        result = method('complete before publication')
        assert len(result) > 0
    finally:
        signal.signal(signal.SIGINT, previous)
        bbpe_rs._bench_dlpack_fault(False, False)


@pytest.mark.parametrize('parallel', [False, True])
def test_confirmed_queued_cancellation(core, parallel):
    if not hasattr(bbpe_rs, '_bench_dlpack_hold_workers'):
        pytest.skip('requires bench-attribution build')
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    bbpe_rs._bench_dlpack_hold_workers(True)
    try:
        method = core.encode_ordinary_parallel_dlpack if parallel else core.encode_ordinary_dlpack
        with pytest.raises(KeyboardInterrupt):
            method('confirmed queued cancellation ' * 100000)
    finally:
        bbpe_rs._bench_dlpack_hold_workers(False)
        signal.signal(signal.SIGINT, previous)
    assert len(method('executor remains healthy')) > 0


def test_rejected_consumer_releases(core):
    obj = core.encode_ordinary_dlpack('rejected')
    capsule = obj.__dlpack__(max_version=(1, 0))
    del capsule
    assert obj._release_count() == 1
    with pytest.raises(BufferError):
        obj.__dlpack__()
