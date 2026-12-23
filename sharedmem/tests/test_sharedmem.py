import numpy
import sharedmem
import time

from numpy.testing import (assert_equal, assert_array_equal,
    assert_almost_equal, assert_array_almost_equal, assert_)
import sys

def test_create():
    a = sharedmem.empty(100, dtype='f8')
    l = list(a)
    b = sharedmem.empty_like(a)
    assert b.shape == a.shape
    b = sharedmem.empty_like(l)
    assert b.shape == a.shape
    c = sharedmem.full(100, 1.0, dtype='f8')
    assert c.shape == a.shape
    c = sharedmem.full_like(a, 1.0)
    assert c.shape == a.shape

def test_scalar():
    s = sharedmem.empty((), dtype='f8')
    s[...] = 1.0
    assert_equal(s, 1.0)

    with sharedmem.MapReduce() as pool:
        def work(i):
            with pool.ordered:
                s[...] = i
        pool.map(work, range(10))

    assert_equal(s, 9)


def run_idle(pool):
    def work(i):
        time.sleep(2.0)

    with pool:
        now = time.time()
        pool.map(work, range(pool.np))

    return time.time() - now

def test_parallel_process():
    pool = sharedmem.MapReduce(np=4)
    assert run_idle(pool) < 3.0

def test_parallel_thread():
    pool = sharedmem.MapReduceByThread(np=4) 
    assert run_idle(pool) < 3.0

from sharedmem import background


def test_background():
    def function1():
        time.sleep(2)
        return True

    re = background(function1)
    now = time.time()
    assert re.wait() == True
    assert int(time.time() - now + 0.5) == 2

def test_background_raise():
    def function2():
        raise Exception('test exception')
        time.sleep(2)
    re = background(function2)
    now = time.time()
    try:
        assert re.wait() == True
    except Exception as e:
        return 

    raise AssertionError("Shall not reach here")

def test_killed():
    import os
    import signal

    with sharedmem.MapReduce() as pool:
        def work(i):
            time.sleep(0.1 * numpy.random.uniform())
            if i == 10:
               os.kill(os.getpid(), signal.SIGKILL)
        try:
            pool.map(work, range(100))
        except sharedmem.WorkerException:
            return

    raise AssertionError("Shall not reach here")

class UnpicklableException(Exception):
    def __reduce__(self):
        raise Exception("This pickle is not supposed to be pickled")

import warnings
def test_unpicklable_raise():
    with sharedmem.MapReduce() as pool:
        def work(i):
            time.sleep(0.1 * numpy.random.uniform())
            if i == 10:
                raise UnpicklableException("Raise an exception")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                pool.map(work, range(100))
            except sharedmem.WorkerException as e:
                assert len(w) == 1
                assert not isinstance(e.reason, UnpicklableException)
                return
    raise AssertionError("Shall not reach here")

class PicklableException(Exception):
    pass

def test_picklable_raise():
    with sharedmem.MapReduce() as pool:
        def work(i):
            time.sleep(0.1 * numpy.random.uniform())
            if i == 10:
                raise PicklableException("Raise an exception")
        try:
            pool.map(work, range(100))
        except sharedmem.WorkerException as e:
            assert isinstance(e.reason, PicklableException)
            return
    raise AssertionError("Shall not reach here")

def test_memory_pickle():
    import pickle
    a = sharedmem.empty(100)
    a[:] = range(100)
    s = pickle.dumps(a)
    b = pickle.loads(s)

    assert isinstance(b, type(a))

    b[:] += 10
    assert (a == b).all()

def test_memory_pickle_reversed():
    import pickle
    a = sharedmem.empty(100)
    a[:] = range(100)
    a = a[::-1]
    s = pickle.dumps(a)
    b = pickle.loads(s)

    assert isinstance(b, type(a))

    b[:] += 10
    assert (a == b).all()

def test_memory_pickle_reshaped():
    import pickle
    a = sharedmem.empty(100)
    a[:] = range(100)
    a = a.reshape(10, 5, 2).transpose((2, 1, 0))
    s = pickle.dumps(a)
    b = pickle.loads(s)

    assert isinstance(b, type(a))

    b[:] += 10
    b = b.transpose((2, 1, 0)).ravel()
    assert (b == numpy.arange(100) + 10).all()

def test_memory_type():
    a = sharedmem.empty(100)
    b = sharedmem.empty(100)
    assert isinstance(b, type(a))

    assert not isinstance(a + 10, type(a))
    assert not isinstance(numpy.sum(a), type(a))
    assert not isinstance(a + b, type(a))
    assert not isinstance(a * b, type(a))

def test_memory_pickle_zero():
    # issue #21
    import pickle
    sha = sharedmem.empty((5,0), dtype='f4')
    b = pickle.dumps(sha)
    shb = pickle.loads(b)
    assert sha.shape == shb.shape

def test_local():
    t = sharedmem.empty(800)
    with sharedmem.MapReduce(np=4) as pool:
        def work(i):
            time.sleep(0.1 * numpy.random.uniform())
            with pool.ordered:
                t[i] = pool.local.rank
        pool.map(work, range(800))
    assert_equal(numpy.unique(t), range(4))

def test_ordered():
    t = sharedmem.empty(800)
    with sharedmem.MapReduce(np=32) as pool:
        def work(i):
            time.sleep(0.1 * numpy.random.uniform())
            with pool.ordered:
                t[i] = time.time()
        pool.map(work, range(800))

        # without ordered, the time is ordered
        assert (t[1:] > t[:-1]).all()

        def work(i):
            time.sleep(0.1 * numpy.random.uniform())
            t[i] = time.time()
        pool.map(work, range(800))
        # without ordered, the ordering is messy
        assert not (t[1:] > t[:-1]).all()

def test_warnings():
    import warnings
    with sharedmem.MapReduce(np=8) as pool:
        def work(i):
            warnings.warn("This shall not be printed")
        pool.map(work, range(8))

def test_critical():
    t = sharedmem.empty((), dtype='i8')
    t[...] = 0
    # FIXME: if the system has one core then this will never fail,
    # even if the critical section is not 
    with sharedmem.MapReduce(np=8) as pool:
        def work(i):
            with pool.critical:
                t[...] = 1
                if i != 30:
                    time.sleep(0.01)
                assert_equal(t, 1)
                t[...] = 0

        pool.map(work, range(16))

        def work(i):
            t[...] = 1
            if i != 30:
                time.sleep(0.01)
            assert_equal(t, 1)
            t[...] = 0

        try:
            pool.map(work, range(16))
        except sharedmem.WorkerException as e:
            assert isinstance(e.reason, AssertionError)
            return 
    raise AssertionError("Shall not reach here.")

def test_sum():
    """ 
        Integrate [0, ... 1.0) with rectangle rule. 
        Compare results from 
        1. direct sum of 'xdx' (filled by subprocesses)
        2. 'shmsum', cummulated by partial sums on each process
        3. sum of partial sums from each process.

    """
    xdx = sharedmem.empty(1024 * 1024 * 128, dtype='f8')
    shmsum = sharedmem.empty((), dtype='f8')

    shmsum[...] = 0.0

    with sharedmem.MapReduce() as pool:

        def work(i):
            s = slice (i, i + chunksize)
            start, end, step = s.indices(len(xdx))

            dx = 1.0 / len(xdx)

            myxdx = numpy.arange(start, end, step) \
                    * 1.0 / len(xdx) * dx

            xdx[s] = myxdx

            a = xdx[s].sum(dtype='f8')

            with pool.critical:
                shmsum[...] += a

            return i, a

        def reduce(i, a):
            # print('chunk', i, 'done', 'local sum', a)
            return a

        chunksize = 1024 * 1024

        r = pool.map(work, range(0, len(xdx), chunksize), reduce=reduce)

    assert_almost_equal(numpy.sum(r, dtype='f8'), shmsum)
    assert_almost_equal(numpy.sum(xdx, dtype='f8'), shmsum)

def test_wordcount():
    """ 
        An example word counting program. The parallelism is per line.

        In reality, the parallelism shall be at least on a file level to
        benefit from sharedmem / multiprocessing.
        
    """
    word_count = {
            'sharedmem': 0,
            'pool': 0,
            }

    with sharedmem.MapReduce() as pool:

        def work(line):
            # create a fresh local counter dictionary
            my_word_count = dict([(word, 0) for word in word_count])

            for word in line.replace('.', ' ').split():
                if word in word_count:
                    my_word_count[word] += 1

            return my_word_count

        def reduce(her_word_count):
            for word in word_count:
                word_count[word] += her_word_count[word]

        with open(__file__, 'r') as f:
            lines = f.readlines()

        pool.map(work, lines, reduce=reduce)

        parallel_result = dict(word_count)

        # establish the ground truth from the sequential counter
        sharedmem.set_debug(True)

        for word in word_count:
            word_count[word] = 0

        pool.map(work, lines, reduce=reduce)
        sharedmem.set_debug(False)

    for word in word_count:
        assert word_count[word] == parallel_result[word]


def test_non_fork_default_start_method():
    """MapReduce must work even when the global start method is spawn or forkserver."""
    import multiprocessing
    import subprocess

    for method in ('spawn', 'forkserver'):
        if method not in multiprocessing.get_all_start_methods():
            continue
        code = "\n".join([
            "import multiprocessing",
            f"multiprocessing.set_start_method({method!r}, force=True)",
            "import sharedmem",
            "out = sharedmem.empty(4, dtype='i8')",
            "out[:] = 0",
            "s = sharedmem.empty((), dtype='i8')",
            "s[...] = 0",
            "with sharedmem.MapReduce(np=2) as pool:",
            "    def work(i):",
            "        with pool.ordered:",
            "            out[i] = i * 2",
            "        with pool.critical:",
            "            s[...] += i",
            "        return i + 1",
            "    r = pool.map(work, range(4))",
            "assert r == [1, 2, 3, 4], r",
            "assert list(out) == [0, 2, 4, 6], list(out)",
            "assert int(s) == 6, int(s)",
        ])
        proc = subprocess.run(
            [sys.executable, '-c', code],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"Failed under start method {method!r}:\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )


def test_ufunc_no_deprecation_warning():
    a = sharedmem.full(10, 2.0, dtype='f8')
    b = sharedmem.full(10, 3.0, dtype='f8')
    s = sharedmem.empty((), dtype='f8')
    s[...] = 5.0

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _ = a + 10
        _ = a + b
        _ = a * b
        b[:] += 10
        _ = numpy.sum(a)
        _ = s + 1.0

    dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert dep_warnings == [], [str(x.message) for x in dep_warnings]


def test_minlength():
    import os
    parent_pid = os.getpid()
    with sharedmem.MapReduce(np=2) as pool:
        def work(i):
            return os.getpid(), pool.local.rank, i
        r = pool.map(work, range(3), minlength=5)
    assert r == [(parent_pid, 0, i) for i in range(3)]


def test_total_memory():
    import os
    if not os.path.exists('/proc/meminfo'):
        return
    mem = sharedmem.total_memory()
    assert isinstance(mem, int) and mem > 0


def test_feeder_completion_race():
    """Regression test for the N.append(j) vs main-receive completion race."""
    class DelayedFinishSeq:
        def __init__(self, n):
            self._n = n
        def __len__(self):
            return self._n
        def __iter__(self):
            for i in range(self._n):
                yield i
            # Delay before StopIteration so workers & main finish all items
            # before feeder executes N.append(j).
            time.sleep(0.2)

    for factory in (sharedmem.MapReduce, sharedmem.MapReduceByThread):
        with factory(np=2) as pool:
            r = pool.map(lambda x: x * 2, DelayedFinishSeq(4))
        assert r == [0, 2, 4, 6]


def test_thread_worker_exception_bounded_queue():
    """Regression test: worker exception in ThreadBackend with >64 items must not deadlock."""
    with sharedmem.MapReduceByThread(np=2) as pool:
        def work(i):
            if i == 0:
                raise ValueError("boom at 0")
            if i == 1:
                # Stay in work(1) past the old R.get(timeout=1) window so master
                # consumes Errors before worker 1 checks it again.
                time.sleep(1.3)
            return i
        try:
            pool.map(work, range(200))
        except sharedmem.WorkerException as e:
            assert isinstance(e.reason, ValueError)
            return
    raise AssertionError("Expected WorkerException")


def test_reduce_exception_no_deadlock():
    """Regression test: exception in reduce() must terminate cleanly on both backends."""
    for factory in (sharedmem.MapReduce, sharedmem.MapReduceByThread):
        with factory(np=2) as pool:
            def work(i):
                return i
            def reduce(x):
                raise RuntimeError("reduce failed")
            try:
                pool.map(work, range(200), reduce=reduce)
            except RuntimeError as e:
                assert "reduce failed" in str(e)
                continue
            raise AssertionError(f"Expected RuntimeError for {factory}")


def test_ordered_worker_exception_no_deadlock():
    """Regression test: worker failing before Ordered must not deadlock waiters."""
    for factory in (sharedmem.MapReduce, sharedmem.MapReduceByThread):
        with factory(np=2) as pool:
            def work(i):
                if i == 0:
                    time.sleep(0.05)
                    raise ValueError("failed before ordered")
                with pool.ordered:
                    return i
            try:
                pool.map(work, range(4))
            except sharedmem.WorkerException as e:
                assert isinstance(e.reason, ValueError)
                continue
            raise AssertionError(f"Expected WorkerException for {factory}")


def test_feeder_exception_no_deadlock():
    """Regression test: exception while iterating sequence must not deadlock."""
    class FailingSeq:
        def __len__(self):
            return 10
        def __iter__(self):
            yield 0
            yield 1
            raise RuntimeError("iterator failed")

    for factory in (sharedmem.MapReduce, sharedmem.MapReduceByThread):
        with factory(np=2) as pool:
            try:
                pool.map(lambda x: x, FailingSeq())
            except sharedmem.WorkerException as e:
                assert isinstance(e.reason, RuntimeError)
                continue
            raise AssertionError(f"Expected WorkerException for {factory}")


def test_ordered_reuse_after_sigkill():
    """Regression test: pool.ordered remains usable after a SIGKILL in an earlier map()."""
    import os
    import signal

    with sharedmem.MapReduce(np=2) as pool:
        def kill_work(i):
            if i == 0:
                os.kill(os.getpid(), signal.SIGKILL)
            with pool.ordered:
                return i

        try:
            pool.map(kill_work, range(4))
            raise AssertionError("Expected WorkerException after SIGKILL")
        except sharedmem.WorkerException:
            pass

        out = sharedmem.empty(4, dtype='i8')
        def ok_work(i):
            with pool.ordered:
                out[i] = i * 3
            return i
        r = pool.map(ok_work, range(4))
        assert r == [0, 1, 2, 3]
        assert list(out) == [0, 3, 6, 9]


def test_killall_nanny_reap_race():
    """Regression test: concurrent killall() SIGTRAP and _workerNanny join() must not race or poison flags."""
    import os
    import signal

    for _ in range(10):
        with sharedmem.MapReduce(np=4) as pool:
            def work(i):
                return i
            def reduce(x):
                raise RuntimeError("reduce boom")
            try:
                pool.map(work, range(100), reduce=reduce)
                raise AssertionError("Expected RuntimeError")
            except RuntimeError:
                pass

        with sharedmem.MapReduce(np=4) as pool:
            def kill_work(i):
                if i == 0:
                    os.kill(os.getpid(), signal.SIGKILL)
                with pool.ordered:
                    return i
            try:
                pool.map(kill_work, range(8))
                raise AssertionError("Expected WorkerException")
            except sharedmem.WorkerException:
                pass



